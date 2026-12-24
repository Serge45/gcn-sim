import os
import signal
import subprocess
from threading import Timer

def test_cgdb_flow():
    # Setup runtime library search path
    env = os.environ.copy()
    rocm_lib_paths = ["/opt/rocm/lib", "/opt/rocm-7.0.0/lib", "/opt/rocm-6.1.3/lib"]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    additional_paths = [p for p in rocm_lib_paths if os.path.exists(p)]
    if additional_paths:
        env["LD_LIBRARY_PATH"] = ":".join(additional_paths + ([existing_ld] if existing_ld else []))

    # 1. Start gcndb in MI mode
    cmd = ["./build/gcndb", "--interpreter=mi", "--args", "./build/tests/real_rocm_app"]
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
            check_mi_session(proc)
        finally:
            timeout.cancel()
            timeout.join()
            stop_session()


def check_mi_session(proc):

    def send(msg):
        print(f"SEND: {msg}")
        proc.stdin.write(msg + "\n")
        proc.stdin.flush()

    def expect(pattern):
        while True:
            line = proc.stdout.readline()
            if not line: break
            print(f"RECV: {line.strip()}")
            if pattern in line:
                return line
        raise AssertionError(f"GDB/MI session closed while waiting for {pattern!r}")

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
    send("-exec-continue")
    expect("^running")
    print("SUCCESS: All GDB/MI integration tests passed!")


if __name__ == "__main__":
    test_cgdb_flow()
