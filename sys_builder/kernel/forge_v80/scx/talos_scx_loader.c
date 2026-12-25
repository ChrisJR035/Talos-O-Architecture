#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <grp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#define DEFAULT_BPF_OBJ "/usr/local/lib/talos/talos_scx.bpf.o"
#define PIN_DIR         "/sys/fs/bpf/talos_scx"
#define PIN_BRAKE_MAP   "/sys/fs/bpf/talos_scx/talos_brake_state"
#define BRAINSTEM_CG    "/sys/fs/cgroup/talos.slice/talos-brainstem.slice"
#define CORTEX_CG       "/sys/fs/cgroup/talos.slice/talos-cortex.slice"

struct talos_scx_config {
    uint64_t brainstem_cgid;
    uint64_t cortex_cgid;
};

static volatile sig_atomic_t g_stop = 0;

static void on_sig(int sig)
{
    (void)sig;
    g_stop = 1;
}

static uint64_t cgroup_ino(const char *path)
{
    struct stat st;
    if (stat(path, &st) != 0)
        return 0;
    return (uint64_t)st.st_ino;
}

static int scx_is_enabled(void)
{
    FILE *f = fopen("/sys/kernel/sched_ext/state", "r");
    if (!f)
        return 0;
    char buf[32] = {0};
    int ok = (fgets(buf, sizeof(buf), f) != NULL && strncmp(buf, "enabled", 7) == 0);
    fclose(f);
    return ok;
}

int main(int argc, char **argv)
{
    const char *obj_path = (argc > 1) ? argv[1] : DEFAULT_BPF_OBJ;
    struct bpf_object *obj = NULL;
    struct bpf_link *link = NULL;
    int err = 0;

    struct sigaction sa = {0};
    sa.sa_handler = on_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    obj = bpf_object__open_file(obj_path, NULL);
    if (!obj) {
        fprintf(stderr, "[SCX] Failed to open %s: %s\n", obj_path, strerror(errno));
        return 1;
    }

    err = bpf_object__load(obj);
    if (err) {
        fprintf(stderr, "[SCX] Failed to load %s: %s\n", obj_path, strerror(-err));
        goto cleanup;
    }

    struct bpf_map *cfg_map = bpf_object__find_map_by_name(obj, "talos_scx_cfg");
    struct bpf_map *brake_map = bpf_object__find_map_by_name(obj, "talos_brake_state");
    struct bpf_map *ops_map = bpf_object__find_map_by_name(obj, "talos_ops");
    if (!cfg_map || !brake_map || !ops_map) {
        fprintf(stderr, "[SCX] Missing required BPF maps in %s\n", obj_path);
        err = -ENOENT;
        goto cleanup;
    }

    struct talos_scx_config cfg = {
        .brainstem_cgid = cgroup_ino(BRAINSTEM_CG),
        .cortex_cgid    = cgroup_ino(CORTEX_CG),
    };
    uint32_t zero = 0;
    err = bpf_map_update_elem(bpf_map__fd(cfg_map), &zero, &cfg, BPF_ANY);
    if (err) {
        fprintf(stderr, "[SCX] Failed to populate talos_scx_cfg: %s\n", strerror(errno));
        goto cleanup;
    }

    mkdir(PIN_DIR, 0750);
    unlink(PIN_BRAKE_MAP);
    err = bpf_map__pin(brake_map, PIN_BRAKE_MAP);
    if (err) {
        fprintf(stderr, "[SCX] Failed to pin %s: %s\n", PIN_BRAKE_MAP, strerror(-err));
        goto cleanup;
    }
    {
        struct group *gr = getgrnam("render");
        if (gr) {
            (void)chown("/sys/fs/bpf", 0, gr->gr_gid);
            (void)chmod("/sys/fs/bpf", 01750);
            (void)chown(PIN_DIR, 0, gr->gr_gid);
            (void)chmod(PIN_DIR, 0750);
            (void)chown(PIN_BRAKE_MAP, 0, gr->gr_gid);
            (void)chmod(PIN_BRAKE_MAP, 0660);
        }
    }

    link = bpf_map__attach_struct_ops(ops_map);
    if (!link) {
        fprintf(stderr, "[SCX] Failed to attach sched_ext struct_ops: %s\n", strerror(errno));
        err = -errno;
        goto cleanup;
    }

    fprintf(stderr, "[SCX] Attached talos_phronesis (brainstem_cgid=%llu, cortex_cgid=%llu, brake_map=%s)\n",
            (unsigned long long)cfg.brainstem_cgid,
            (unsigned long long)cfg.cortex_cgid,
            PIN_BRAKE_MAP);
    fflush(stderr);

    while (!g_stop) {
        sleep(1);
        if (!scx_is_enabled()) {
            fprintf(stderr, "[SCX] Kernel reported sched_ext no longer enabled; exiting cleanly.\n");
            err = 1;
            break;
        }
    }

cleanup:
    if (link)
        bpf_link__destroy(link);
    unlink(PIN_BRAKE_MAP);
    rmdir(PIN_DIR);
    if (obj)
        bpf_object__close(obj);
    return err ? 1 : 0;
}
