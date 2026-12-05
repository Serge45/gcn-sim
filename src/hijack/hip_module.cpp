#include "hijack_internal.h"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <elf.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

extern char** environ;

using namespace gcnsim::hijack_detail;

namespace {

std::mutex g_loaded_modules_mutex;
std::vector<gcnsim::HsacoModule*> g_loaded_modules;
std::unordered_map<gcnsim::HsacoModule*, std::string> g_module_temp_files;
std::unordered_set<std::string> g_tracked_temp_files;

struct TempFileCleanup {
    ~TempFileCleanup() {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        for (const auto& path : g_tracked_temp_files) {
            unlink(path.c_str());
        }
        g_tracked_temp_files.clear();
        g_module_temp_files.clear();
    }
};
TempFileCleanup g_temp_file_cleanup;

bool run_bundler_unbundle(
    const std::string& bundler,
    const std::string& input,
    const std::string& target,
    const std::string& output) {
    std::string arg_input = "--input=" + input;
    std::string arg_targets = "--targets=" + target;
    std::string arg_output = "-output=" + output;

    std::vector<std::string> args = {
        bundler,
        "--unbundle",
        "--type=o",
        arg_input,
        arg_targets,
        arg_output,
        "--allow-missing-bundles"
    };
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) {
        return false;
    }
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    pid_t pid = -1;
    int rc = posix_spawn(&pid, bundler.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0 || pid <= 0) {
        return false;
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            return false;
        }
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

} // namespace

extern "C" {

gcnsim::hipError_t hipModuleLoad(gcnsim::hipModule_t* module, const char* fname) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t*, const char*)>("hipModuleLoad");
        if (real_func) return real_func(module, fname);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!module || !fname) return record_hip_error(gcnsim::hipErrorInvalidValue);

    std::string err;
    std::string path_to_load = fname;

    // 1. Fallback for -xnack- / -xnack+ if .hsaco path doesn't exist directly
    if (!std::ifstream(path_to_load).is_open() && path_to_load.size() > 6 && path_to_load.substr(path_to_load.size() - 6) == ".hsaco") {
        std::string try_xnack_neg = path_to_load.substr(0, path_to_load.size() - 6) + "-xnack-.hsaco";
        if (std::ifstream(try_xnack_neg).is_open()) {
            path_to_load = try_xnack_neg;
        } else {
            std::string try_xnack_pos = path_to_load.substr(0, path_to_load.size() - 6) + "-xnack+.hsaco";
            if (std::ifstream(try_xnack_pos).is_open()) {
                path_to_load = try_xnack_pos;
            }
        }
    }

    // 2. Handle CCOB (Compressed Code Object Bundle) from Tensile
    std::string temp_unbundled_path;
    std::ifstream check_file(path_to_load, std::ios::binary);
    if (check_file.is_open()) {
        char magic[4] = {0};
        check_file.read(magic, 4);
        if (magic[0] == 'C' && magic[1] == 'C' && magic[2] == 'O' && magic[3] == 'B') {
            check_file.close();
            const char* env_arch = std::getenv("GCN_SIM_ARCH");
            std::string arch = gcnsim::canonical_isa_arch(env_arch ? env_arch : "gfx90a");

            size_t last_slash = path_to_load.find_last_of("/\\");
            std::string base_name = (last_slash != std::string::npos) ? path_to_load.substr(last_slash + 1) : path_to_load;
            std::string unbundled = "/tmp/gcnsim_" + std::to_string(getpid()) + "_" + base_name + "_" + arch + ".co";

            std::ifstream test_unbundled(unbundled);
            if (!test_unbundled.is_open()) {
                std::string bundler = "/opt/rocm/lib/llvm/bin/clang-offload-bundler";
                if (!std::ifstream(bundler).is_open()) bundler = "/opt/rocm/bin/clang-offload-bundler";
                bool ok = run_bundler_unbundle(bundler, path_to_load, "hip-amdgcn-amd-amdhsa--" + arch, unbundled);
                if (!ok || !std::ifstream(unbundled).is_open()) {
                    run_bundler_unbundle(bundler, path_to_load, "hipv4-amdgcn-amd-amdhsa--" + arch, unbundled);
                }
            }
            if (std::ifstream(unbundled).is_open()) {
                path_to_load = unbundled;
                temp_unbundled_path = unbundled;
                std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
                g_tracked_temp_files.insert(unbundled);
            }
        }
    }

    auto mod = gcnsim::load_hsaco(path_to_load, err);
    if (!mod && !path_to_load.empty() && path_to_load[0] != '/') {
        std::string err2;
        std::string try_path = "../" + path_to_load;
        mod = gcnsim::load_hsaco(try_path, err2);
        if (!mod) {
            try_path = "../../" + path_to_load;
            mod = gcnsim::load_hsaco(try_path, err2);
        }
        if (mod) {
            path_to_load = try_path;
        }
    }

    if (!mod) {
        if (!temp_unbundled_path.empty()) {
            std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
            bool still_in_use = false;
            for (const auto& kv : g_module_temp_files) {
                if (kv.second == temp_unbundled_path) {
                    still_in_use = true;
                    break;
                }
            }
            if (!still_in_use) {
                unlink(temp_unbundled_path.c_str());
                g_tracked_temp_files.erase(temp_unbundled_path);
            }
        }
        std::cerr << "[gcnsim_hip] hipModuleLoad failed to load " << fname << ": " << err << std::endl;
        return record_hip_error(gcnsim::hipErrorNotFound);
    }

    auto* heap_mod = new gcnsim::HsacoModule(std::move(*mod));
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        g_loaded_modules.push_back(heap_mod);
        if (!temp_unbundled_path.empty()) {
            g_module_temp_files[heap_mod] = temp_unbundled_path;
        }
    }
    *module = reinterpret_cast<gcnsim::hipModule_t>(heap_mod);
    return gcnsim::hipSuccess;
}

static size_t get_inmemory_elf_size(const void* image) {
    if (!image) return 0;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(image);
    if (bytes[0] != 0x7f || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') {
        return 0;
    }
    const Elf64_Ehdr* ehdr = reinterpret_cast<const Elf64_Ehdr*>(image);
    size_t max_size = sizeof(Elf64_Ehdr);
    if (ehdr->e_phoff > 0) {
        max_size = std::max(max_size, (size_t)(ehdr->e_phoff + ehdr->e_phentsize * ehdr->e_phnum));
    }
    if (ehdr->e_shoff > 0) {
        max_size = std::max(max_size, (size_t)(ehdr->e_shoff + ehdr->e_shentsize * ehdr->e_shnum));
        const Elf64_Shdr* shdrs = reinterpret_cast<const Elf64_Shdr*>(bytes + ehdr->e_shoff);
        for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
            if (shdrs[i].sh_type != SHT_NOBITS) {
                max_size = std::max(max_size, (size_t)(shdrs[i].sh_offset + shdrs[i].sh_size));
            }
        }
    }
    return max_size;
}

gcnsim::hipError_t hipModuleLoadData(gcnsim::hipModule_t* module, const void* image) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t*, const void*)>("hipModuleLoadData");
        if (real_func) return real_func(module, image);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!module || !image) return gcnsim::hipErrorInvalidValue;

    size_t size = get_inmemory_elf_size(image);
    if (size == 0) return gcnsim::hipErrorInvalidImage;

    std::string err;
    auto mod = gcnsim::load_hsaco_from_memory(reinterpret_cast<const uint8_t*>(image), size, err);
    if (!mod) {
        std::cerr << "[gcnsim_hip] hipModuleLoadData failed: " << err << std::endl;
        return gcnsim::hipErrorInvalidImage;
    }

    auto* heap_mod = new gcnsim::HsacoModule(std::move(*mod));
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        g_loaded_modules.push_back(heap_mod);
    }
    *module = reinterpret_cast<gcnsim::hipModule_t>(heap_mod);
    return gcnsim::hipSuccess;
}

gcnsim::hipError_t hipModuleLoadDataEx(
    gcnsim::hipModule_t* module,
    const void* image,
    unsigned int numOptions,
    gcnsim::hipJitOption* options,
    void** optionValues
) {
    (void)numOptions; (void)options; (void)optionValues;
    return hipModuleLoadData(module, image);
}

gcnsim::hipError_t hipModuleGetFunction(gcnsim::hipFunction_t* function, gcnsim::hipModule_t module, const char* name) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipFunction_t*, gcnsim::hipModule_t, const char*)>("hipModuleGetFunction");
        if (real_func) return real_func(function, module, name);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (!function || !name) return gcnsim::hipErrorInvalidValue;

    auto* heap_mod = reinterpret_cast<gcnsim::HsacoModule*>(module);
    if (heap_mod) {
        for (const auto& k : heap_mod->kernels) {
            if (k.name == name) {
                *function = reinterpret_cast<gcnsim::hipFunction_t>(const_cast<gcnsim::KernelInfo*>(&k));
                return gcnsim::hipSuccess;
            }
        }
    }

    // Fallback: search across all loaded modules
    size_t mod_count = 0;
    {
        std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
        mod_count = g_loaded_modules.size();
        for (auto* m : g_loaded_modules) {
            if (m == heap_mod) continue;
            for (const auto& k : m->kernels) {
                if (k.name == name) {
                    *function = reinterpret_cast<gcnsim::hipFunction_t>(const_cast<gcnsim::KernelInfo*>(&k));
                    return gcnsim::hipSuccess;
                }
            }
        }
    }

    std::cerr << "[gcnsim_hip] hipModuleGetFunction: kernel " << name << " not found in module (searched " << mod_count << " modules)" << std::endl;
    return gcnsim::hipErrorNotFound;
}

gcnsim::hipError_t hipModuleUnload(gcnsim::hipModule_t module) {
    if (!gcnsim::HijackManager::Get().IsGlobalEnabled()) {
        static auto real_func = get_real_symbol<gcnsim::hipError_t(*)(gcnsim::hipModule_t)>("hipModuleUnload");
        if (real_func) return real_func(module);
        return gcnsim::hipErrorLaunchFailure;
    }
    if (module) {
        auto* heap_mod = reinterpret_cast<gcnsim::HsacoModule*>(module);
        std::string temp_to_unlink;
        {
            std::lock_guard<std::mutex> lock(g_loaded_modules_mutex);
            g_loaded_modules.erase(
                std::remove(g_loaded_modules.begin(), g_loaded_modules.end(), heap_mod),
                g_loaded_modules.end());
            auto it = g_module_temp_files.find(heap_mod);
            if (it != g_module_temp_files.end()) {
                std::string candidate = it->second;
                g_module_temp_files.erase(it);
                bool still_in_use = false;
                for (const auto& kv : g_module_temp_files) {
                    if (kv.second == candidate) {
                        still_in_use = true;
                        break;
                    }
                }
                if (!still_in_use) {
                    temp_to_unlink = std::move(candidate);
                    g_tracked_temp_files.erase(temp_to_unlink);
                }
            }
        }
        if (!temp_to_unlink.empty()) {
            unlink(temp_to_unlink.c_str());
        }
        delete heap_mod;
    }
    return gcnsim::hipSuccess;
}

} // extern "C"
