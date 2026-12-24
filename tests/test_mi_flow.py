import argparse
import os
import re
import signal
import subprocess
from contextlib import contextmanager
from threading import Timer


@contextmanager
def debugger_session(gcndb, app, *app_args, mi=True):
    # Setup runtime library search path
    env = os.environ.copy()
    rocm_lib_paths = ["/opt/rocm/lib", "/opt/rocm-7.0.0/lib", "/opt/rocm-6.1.3/lib"]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    additional_paths = [p for p in rocm_lib_paths if os.path.exists(p)]
    if additional_paths:
        env["LD_LIBRARY_PATH"] = ":".join(additional_paths + ([existing_ld] if existing_ld else []))
    env["GCN_SIM_ARCH"] = "gfx90a"

    cmd = [gcndb]
    if mi:
        cmd.append("--interpreter=mi")
    else:
        env.pop("GCNSIM_MI_MODE", None)
    cmd.extend(["--args", app, *app_args])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1, env=env, start_new_session=True) as proc:
        def stop_session():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        timeout = Timer(30, stop_session)
        timeout.start()
        try:
            yield proc
        finally:
            timeout.cancel()
            timeout.join()
            stop_session()


def mi_commands(proc):

    def send(msg):
        print(f"SEND: {msg}")
        proc.stdin.write(msg + "\n")
        proc.stdin.flush()

    def expect(pattern):
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            print(f"RECV: {line.strip()}")
            if pattern in line:
                return line
            if line.startswith("^error"):
                raise AssertionError(f"GDB/MI error while waiting for {pattern!r}: {line.strip()}")
        raise AssertionError(f"GDB/MI session closed while waiting for {pattern!r}")

    return send, expect


def check_mi_session(proc):
    send, expect = mi_commands(proc)
    expect("=thread-group-added")
    send("-list-features")
    expect("^done,features=")
    send("-break-insert vector_add")
    expect("^done,bkpt=")
    send("run")
    expect('*stopped,reason="breakpoint-hit"')

    send("-thread-info")
    assert 'target-id="Wave' in expect("^done,threads=")
    send("-stack-list-frames")
    assert 'func="_Z10vector_addPKfS0_Pfi"' in expect("^done,stack=[frame=")
    send("-stack-list-arguments 0 0 0")
    assert 'name="N",value="256"' in expect("^done,stack-args=[")
    send("-stack-list-variables")
    assert 'name="N"' in expect("^done,variables=[")

    send("-data-list-register-names")
    expect("^done,register-names=[")
    send("-data-list-register-values x 0 1 2 110 622 623")
    assert 'value="0x' in expect("^done,register-values=[")

    send("-var-create varN * N")
    expect('^done,name="varN"')
    send("-var-evaluate-expression varN")
    expect('^done,value="256"')

    send("-data-read-memory-bytes 0x1000 16")
    expect("^error,")
    send("-exec-step-instruction")
    expect("^running")
    expect('*stopped,reason="end-stepping-range"')
    send("-exec-step")
    expect("^running")
    assert "line=" in expect('*stopped,reason="end-stepping-range"')
    send("-break-delete 1")
    expect("^done")
    send("-exec-continue")
    expect("^running")
    assert proc.wait(timeout=5) == 0, "Vector-add host verification failed"


def check_tail(proc, scenario):
    send, expect = mi_commands(proc)

    def value(expression):
        send(f"-var-create - * {expression}")
        reply = expect("^done,name=")
        return int(re.search(r'value="(0x[0-9a-f]+)"', reply)[1], 16)

    def step_to(offset):
        send("-exec-step-instruction")
        expect("^running")
        stopped = expect('*stopped,reason="end-stepping-range"')
        assert f'addr="{entry + offset:#018x}"' in stopped
        assert value("$pc_offset") == offset

    def memory():
        send(f"-data-read-memory-bytes {output + 64 * 4:#x} 16")
        reply = expect("^done,memory=")
        return bytes.fromhex(re.search(r'contents="([0-9a-f]+)"', reply)[1])

    expect("=thread-group-added")
    # Break just before EXEC is intersected with the per-lane comparison.
    send("-break-insert *0x38")
    expect("^done,bkpt=")
    send("-exec-run")
    expect('*stopped,reason="end-stepping-range"')
    send("-exec-continue")
    expect("^running")
    full_stop = expect('*stopped,reason="breakpoint-hit"')
    entry = int(re.search(r'addr="(0x[0-9a-f]+)"', full_stop)[1], 16) - 0x38
    assert 'thread-id="1"' in full_stop
    assert value("$exec") == 0xFFFFFFFFFFFFFFFF
    send("-exec-continue")
    expect("^running")
    tail_stop = expect('*stopped,reason="breakpoint-hit"')
    assert 'thread-id="2"' in tail_stop
    assert f'addr="{entry + 0x38:#018x}"' in tail_stop
    send("-thread-info")
    threads = expect("^done,threads=")
    assert "Wave 0 (WG 1,0,0)" in threads and "WG 0,0,0" not in threads
    assert value("$exec") == 0b111
    assert value("$v1[1]") == 65
    assert value("$v1[2]") == 66
    output = value("output")
    assert memory() == bytes.fromhex("ffffffff ffffffff ffffffff ffffffff")

    wrong_lane = scenario == "wrong-lane"
    step_to(0x3C)
    assert value("$exec") == (0b011 if wrong_lane else 0b101)
    step_to(0x40)
    step_to(0x44)
    assert value("$v2[1]") == (260 if wrong_lane else 0)
    assert value("$v2[2]") == (0 if wrong_lane else 264)
    step_to(0x4C)
    expected = "40000000 41000000 ffffffff ffffffff" if wrong_lane else "40000000 ffffffff 42000000 ffffffff"
    assert memory() == bytes.fromhex(expected)
    send("-exec-continue")
    expect("^running")
    assert proc.wait(timeout=5) == (2 if wrong_lane else 0)


def check_unsupported(proc):
    send, expect = mi_commands(proc)
    expect("=thread-group-added")
    send("-exec-run")
    expect('*stopped,reason="end-stepping-range"')
    send("-exec-continue")
    expect("^running")
    stopped = expect('*stopped,reason="unsupported-instruction"')
    assert 'arch="gfx90a"' in stopped and "pc=0x54" in stopped
    send("-var-create - * $pc_offset")
    assert 'value="0x54"' in expect("^done,name=")
    send("-exec-continue")
    expect("^running")
    assert proc.wait(timeout=5) == 1


def check_cli_replay(proc):
    def command(line=None):
        if line is not None:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
        prompt = "(gdb) "
        reply = ""
        while not reply.endswith(prompt):
            char = proc.stdout.read(1)
            if not char:
                raise AssertionError(f"CLI closed after {line!r}: {reply}")
            reply += char
        print(reply)
        return reply[:-len(prompt)]

    command()
    assert "Breakpoint 1 at 0x38" in command("break *0x38")
    command("run")
    command("continue")
    command("continue")
    assert command("p $exec").strip() == "0x7"
    command("si")
    assert command("p $exec").strip() == "0x3"
    command("si")
    command("si")
    assert command("p $pc_offset").strip() == "0x44"
    assert command("p $v2[1]").strip() == "0x104"
    proc.stdin.write("continue\n")
    proc.stdin.flush()
    assert proc.wait(timeout=5) == 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gcndb", nargs="?", default="./build/gcndb")
    parser.add_argument("app", nargs="?", default="./build/tests/real_rocm_app")
    parser.add_argument("hsaco", nargs="?")
    args = parser.parse_args()
    if args.hsaco is None:
        with debugger_session(args.gcndb, args.app) as proc:
            check_mi_session(proc)
    else:
        for scenario in ("fixed", "wrong-lane"):
            with debugger_session(args.gcndb, args.app, args.hsaco, scenario) as proc:
                check_tail(proc, scenario)
        with debugger_session(args.gcndb, args.app, args.hsaco, "unsupported") as proc:
            check_unsupported(proc)
        with debugger_session(args.gcndb, args.app, args.hsaco, "wrong-lane", mi=False) as proc:
            check_cli_replay(proc)


if __name__ == "__main__":
    main()
