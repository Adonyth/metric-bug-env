"""Linux sandbox for one grading process: the counterpart of the macOS ``sandbox-exec`` profile.

The grader copies this file into the run directory and starts

    python -I -S -B linux_sandbox.py <policy.json> <runner.py>

It locks its own process down for good and then runs the runner in the same process, so
nothing has to be executed after the lock. It needs only the standard library, no helper
program, and no privileges for the default layer:

- **Files.** ``landlock``: only the paths in the policy can be opened, the rest of the file
  system cannot. Where the kernel has no Landlock, ``namespace``: a private mount namespace
  whose root holds only those paths (needs root or unprivileged user namespaces). There is
  no third choice: if neither works, this process exits before any candidate code runs.
- **System calls.** A seccomp allowlist. No sockets of any kind, no new processes, no
  programs started, no signals to other processes, no changes to file modes or owners, no
  mounts, no tracing. Threads are allowed. Everything not listed fails.
- **Resources.** Address space, open files; the runner adds CPU time, file size, core dumps.
- **Privileges.** ``no_new_privs`` is set and all capabilities are dropped, for root too.

``linux_probe.py`` checks all of this on the machine before the grader relies on it.
"""

import ctypes
import json
import os
import platform
import struct
import sys
import types

CONFINED = "confined"

_libc = ctypes.CDLL(None, use_errno=True)
_libc.syscall.restype = ctypes.c_long

# --------------------------------------------------------------------------- system calls

# Numbers from the kernel's tables: arch/x86/entry/syscalls/syscall_64.tbl, and
# include/uapi/asm-generic/unistd.h for arm64. Only the calls named in this file.
_X86_64 = {
    "read": 0, "write": 1, "open": 2, "close": 3, "stat": 4, "fstat": 5, "lstat": 6, "poll": 7, "lseek": 8,
    "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "rt_sigaction": 13, "rt_sigprocmask": 14,
    "rt_sigreturn": 15, "ioctl": 16, "pread64": 17, "pwrite64": 18, "readv": 19, "writev": 20, "access": 21,
    "pipe": 22, "select": 23, "sched_yield": 24, "mremap": 25, "msync": 26, "madvise": 28,
    "dup": 32, "dup2": 33, "pause": 34, "nanosleep": 35, "getitimer": 36, "alarm": 37, "setitimer": 38,
    "getpid": 39, "sendfile": 40, "clone": 56, "fork": 57, "vfork": 58, "execve": 59, "exit": 60,
    "kill": 62, "uname": 63, "fcntl": 72, "flock": 73, "fsync": 74, "fdatasync": 75, "ftruncate": 77,
    "getdents": 78, "getcwd": 79, "chdir": 80, "fchdir": 81, "rename": 82, "mkdir": 83, "rmdir": 84,
    "unlink": 87, "readlink": 89, "umask": 95, "gettimeofday": 96, "getrlimit": 97, "getrusage": 98,
    "sysinfo": 99, "times": 100, "getuid": 102, "getgid": 104, "geteuid": 107, "getegid": 108,
    "getppid": 110, "getpgrp": 111, "getgroups": 115, "getresuid": 118, "getresgid": 120, "getpgid": 121,
    "getsid": 124, "capset": 126, "rt_sigpending": 127, "rt_sigtimedwait": 128, "rt_sigsuspend": 130,
    "sigaltstack": 131, "statfs": 137, "fstatfs": 138, "prctl": 157, "arch_prctl": 158, "gettid": 186,
    "time": 201, "futex": 202, "sched_getaffinity": 204, "getdents64": 217, "set_tid_address": 218,
    "fadvise64": 221, "clock_gettime": 228, "clock_getres": 229, "clock_nanosleep": 230, "exit_group": 231,
    "tgkill": 234, "openat": 257, "mkdirat": 258, "newfstatat": 262, "unlinkat": 263, "renameat": 264,
    "readlinkat": 267, "faccessat": 269, "pselect6": 270, "ppoll": 271, "set_robust_list": 273,
    "get_robust_list": 274, "fallocate": 285, "dup3": 292, "pipe2": 293, "preadv": 295, "pwritev": 296,
    "prlimit64": 302, "getcpu": 309, "renameat2": 316, "seccomp": 317, "getrandom": 318, "execveat": 322,
    "membarrier": 324, "copy_file_range": 326, "statx": 332, "rseq": 334, "clone3": 435, "close_range": 436,
    "faccessat2": 439, "landlock_create_ruleset": 444, "landlock_add_rule": 445, "landlock_restrict_self": 446,
    "mount": 165, "umount2": 166, "pivot_root": 155, "unshare": 272,
}
_AARCH64 = {
    "getcwd": 17, "dup": 23, "dup3": 24, "fcntl": 25, "ioctl": 29, "flock": 32, "mkdirat": 34, "unlinkat": 35,
    "renameat": 38, "umount2": 39, "mount": 40, "pivot_root": 41, "statfs": 43, "fstatfs": 44, "ftruncate": 46,
    "fallocate": 47, "faccessat": 48, "chdir": 49, "fchdir": 50, "openat": 56, "close": 57, "pipe2": 59,
    "getdents64": 61, "lseek": 62, "read": 63, "write": 64, "readv": 65, "writev": 66, "pread64": 67,
    "pwrite64": 68, "preadv": 69, "pwritev": 70, "sendfile": 71, "pselect6": 72, "ppoll": 73,
    "readlinkat": 78, "newfstatat": 79, "fstat": 80, "fsync": 82, "fdatasync": 83, "capset": 91, "exit": 93,
    "exit_group": 94, "set_tid_address": 96, "unshare": 97, "futex": 98, "set_robust_list": 99,
    "get_robust_list": 100, "nanosleep": 101, "getitimer": 102, "setitimer": 103, "clock_gettime": 113,
    "clock_getres": 114, "clock_nanosleep": 115, "sched_getaffinity": 123, "sched_yield": 124, "kill": 129,
    "tgkill": 131, "sigaltstack": 132, "rt_sigsuspend": 133, "rt_sigaction": 134, "rt_sigprocmask": 135,
    "rt_sigpending": 136, "rt_sigtimedwait": 137, "rt_sigreturn": 139, "getresuid": 148, "getresgid": 150,
    "times": 153, "getpgid": 155, "getsid": 156, "getgroups": 158, "uname": 160, "getrlimit": 163,
    "getrusage": 165, "umask": 166, "prctl": 167, "getcpu": 168, "gettimeofday": 169, "getpid": 172,
    "getppid": 173, "getuid": 174, "geteuid": 175, "getgid": 176, "getegid": 177, "gettid": 178,
    "sysinfo": 179, "brk": 214, "munmap": 215, "mremap": 216, "clone": 220, "execve": 221, "mmap": 222,
    "fadvise64": 223, "mprotect": 226, "msync": 227, "madvise": 233, "prlimit64": 261,
    "renameat2": 276, "seccomp": 277, "getrandom": 278, "execveat": 281, "membarrier": 283,
    "copy_file_range": 285, "statx": 291, "rseq": 293, "clone3": 435, "close_range": 436, "faccessat2": 439,
    "landlock_create_ruleset": 444, "landlock_add_rule": 445, "landlock_restrict_self": 446,
}
_ARCH = {  # machine -> (AUDIT_ARCH_*, table)
    "x86_64": (0xC000003E, _X86_64),
    "aarch64": (0xC00000B7, _AARCH64),
}

# Allowed whatever the arguments are. Files are limited by the file layer, not here.
_ALLOWED = """
    read write close stat fstat lstat newfstatat statx poll ppoll select pselect6 lseek pread64 pwrite64
    readv writev preadv pwritev sendfile copy_file_range access faccessat faccessat2 readlink readlinkat
    getdents getdents64 getcwd chdir fchdir mkdir mkdirat rmdir unlink unlinkat rename renameat renameat2
    ftruncate fallocate fsync fdatasync flock statfs fstatfs umask fadvise64 close_range
    pipe pipe2 dup dup2 dup3
    mmap mprotect munmap mremap brk msync madvise membarrier
    futex set_robust_list get_robust_list set_tid_address rseq gettid sched_yield sched_getaffinity getcpu
    rt_sigaction rt_sigprocmask rt_sigreturn rt_sigpending rt_sigtimedwait rt_sigsuspend sigaltstack
    nanosleep clock_nanosleep clock_gettime clock_getres gettimeofday time times getitimer setitimer alarm pause
    getpid getppid getpgrp getpgid getsid getuid geteuid getgid getegid getgroups getresuid getresgid
    getrlimit getrusage sysinfo uname getrandom arch_prctl exit exit_group
""".split()

# Allowed for these commands only. fcntl and ioctl can also direct signals at another process.
_FCNTL = (0, 1, 2, 3, 4, 5, 6, 7, 36, 37, 38, 1030)  # DUPFD, GET/SETFD, GET/SETFL, locks, DUPFD_CLOEXEC
_IOCTL = (0x5401, 0x5413, 0x541B, 0x5421, 0x5450, 0x5451)  # TCGETS, TIOCGWINSZ, FIONREAD, FIONBIO, FIO(N)CLEX

_O_TRUNC, _O_ACCMODE = 0o1000, 3

_EPERM, _ENOSYS = 1, 38
_CLONE_THREAD = 0x00010000
_RET_ALLOW, _RET_ERRNO, _RET_KILL = 0x7FFF0000, 0x00050000, 0x80000000
_LD_ABS, _JEQ, _JSET, _AND, _RET = 0x20, 0x15, 0x45, 0x54, 0x06


def _check(result, what):
    if result < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"{what}: {os.strerror(err)}")
    return result


def _arch():
    machine = platform.machine()
    if machine not in _ARCH or struct.calcsize("P") != 8 or sys.byteorder != "little":
        raise OSError(f"no system call table for {machine}")
    return _ARCH[machine]


def _syscall(name, *args):
    """A raw system call; pointers and integers are passed as 64-bit values."""
    number = _arch()[1][name]
    converted = [ctypes.c_long(a) if isinstance(a, int) else a for a in args]
    return _check(_libc.syscall(ctypes.c_long(number), *converted), name)


def seccomp_filter(pid):
    """The BPF program, as a list of (code, jt, jf, k)."""
    audit_arch, table = _arch()
    nr, arch, arg0, arg1, arg2 = 0, 4, 16, 24, 32  # offsets in struct seccomp_data; low 32 bits of the arguments
    prog = [
        (_LD_ABS, 0, 0, arch),
        (_JEQ, 1, 0, audit_arch),
        (_RET, 0, 0, _RET_KILL),
        (_LD_ABS, 0, 0, nr),
    ]
    for name in _ALLOWED:
        if name in table:
            prog += [(_JEQ, 0, 1, table[name]), (_RET, 0, 0, _RET_ALLOW)]

    def only(name, argument, values):
        """Allow the call when the low 32 bits of the argument are one of the values."""
        tests = []
        for value in values:
            tests += [(_JEQ, 0, 1, value), (_RET, 0, 0, _RET_ALLOW)]
        body = [(_LD_ABS, 0, 0, argument), *tests, (_RET, 0, 0, _RET_ERRNO | _EPERM)]
        return [(_JEQ, 0, len(body), table[name]), *body]

    prog += only("fcntl", arg1, _FCNTL)
    prog += only("ioctl", arg1, _IOCTL)
    prog += only("tgkill", arg0, (pid,))  # abort() signals its own process
    prog += only("prlimit64", arg0, (0, pid))
    # An open that truncates must ask for write access, which the file layer then checks.
    # Otherwise Landlock before ABI 3 lets a read-only open empty any file that is readable.
    for name, flags in (("open", arg1), ("openat", arg2)):
        if name in table:
            prog += [
                (_JEQ, 0, 8, table[name]),
                (_LD_ABS, 0, 0, flags),
                (_JSET, 1, 0, _O_TRUNC),
                (_RET, 0, 0, _RET_ALLOW),
                (_AND, 0, 0, _O_ACCMODE),
                (_JEQ, 1, 0, os.O_WRONLY),
                (_JEQ, 0, 1, os.O_RDWR),
                (_RET, 0, 0, _RET_ALLOW),
                (_RET, 0, 0, _RET_ERRNO | _EPERM),
            ]
    # A new thread is allowed, a new process is not. clone3 passes its flags in memory, where
    # a filter cannot look; ENOSYS makes libc fall back to clone.
    prog += [
        (_JEQ, 0, 4, table["clone"]),
        (_LD_ABS, 0, 0, arg0),
        (_JSET, 0, 1, _CLONE_THREAD),
        (_RET, 0, 0, _RET_ALLOW),
        (_RET, 0, 0, _RET_ERRNO | _EPERM),
    ]
    for name in ("fork", "vfork", "execve", "execveat", "kill"):
        if name in table:
            prog += [(_JEQ, 0, 1, table[name]), (_RET, 0, 0, _RET_ERRNO | _EPERM)]
    prog.append((_RET, 0, 0, _RET_ERRNO | _ENOSYS))
    return prog


def _apply_seccomp():
    class Filter(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(Filter))]

    prog = seccomp_filter(os.getpid())
    filters = (Filter * len(prog))(*[Filter(*ins) for ins in prog])
    program = Program(len(prog), filters)
    SECCOMP_SET_MODE_FILTER, TSYNC = 1, 1
    # With TSYNC a positive result is the id of a thread that did not take the filter.
    if _syscall("seccomp", SECCOMP_SET_MODE_FILTER, TSYNC, ctypes.byref(program)) != 0:
        raise OSError("seccomp: a thread did not take the filter")


# --------------------------------------------------------------------------- privileges


def _no_new_privs():
    PR_SET_NO_NEW_PRIVS = 38
    _check(_libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(no_new_privs)")


def _drop_capabilities():
    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    header = Header(0x20080522, 0)
    _syscall("capset", ctypes.byref(header), ctypes.byref((ctypes.c_uint32 * 6)()))


def _limit_resources(policy):
    import resource

    for limit, value in ((resource.RLIMIT_AS, policy["memory_bytes"]), (resource.RLIMIT_NOFILE, policy["open_files"])):
        resource.setrlimit(limit, (value, value))


# --------------------------------------------------------------------------- files: Landlock

_FS_READ_FILE, _FS_READ_DIR = 1 << 2, 1 << 3
_FS_V1 = (1 << 13) - 1  # execute, write, read, remove, make_*: every right of ABI 1
_FS_FILE_RIGHTS = 0b111 | 1 << 14 | 1 << 15  # the rights a rule on a single file may have
_FS_BY_ABI = {2: 1 << 13, 3: 1 << 14, 5: 1 << 15}  # refer, truncate, ioctl_dev


def landlock_abi():
    LANDLOCK_CREATE_RULESET_VERSION = 1
    try:
        return _syscall("landlock_create_ruleset", None, 0, LANDLOCK_CREATE_RULESET_VERSION)
    except OSError:
        return 0


def _apply_landlock(policy):
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available in this kernel")
    handled = _FS_V1
    for version, right in _FS_BY_ABI.items():
        if abi >= version:
            handled |= right
    attr = ctypes.c_uint64(handled)
    ruleset = _syscall("landlock_create_ruleset", ctypes.byref(attr), 8, 0)

    def allow(path, rights):
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            return
        if not os.path.isdir(path):
            rights &= _FS_FILE_RIGHTS
        rule = ctypes.create_string_buffer(struct.pack("<Qi", rights & handled, fd))
        _syscall("landlock_add_rule", ruleset, 1, rule, 0)
        os.close(fd)

    denied = [os.path.realpath(p) for p in policy["deny_read"]]

    def allow_read(path):
        """Read access to everything under ``path`` except the denied directories.

        Landlock can only add access, so a tree that holds a denied directory is granted
        entry by entry. Listing a directory has no such exception: the names of the files in
        the denied directory stay visible, their contents do not."""
        inside = [d for d in denied if d == path or d.startswith(path.rstrip("/") + "/")]
        if path in denied:
            return
        if not inside:
            allow(path, _FS_READ_FILE | _FS_READ_DIR)
            return
        allow(path, _FS_READ_DIR)
        for entry in os.scandir(path):
            if not entry.is_symlink():  # a link adds nothing: rules apply to the target's own path
                allow_read(entry.path)

    for path in policy["read"]:
        allow_read(os.path.realpath(path))
    run_dir = os.path.realpath(policy["run_dir"])
    execute, make_char, make_sock, make_fifo, make_block, make_sym = 1 << 0, 1 << 6, 1 << 9, 1 << 10, 1 << 11, 1 << 12
    allow(run_dir, handled & ~(execute | make_char | make_sock | make_fifo | make_block | make_sym))
    allow("/dev/null", _FS_READ_FILE | (1 << 1) | (1 << 14))
    _syscall("landlock_restrict_self", ruleset, 0)
    os.close(ruleset)


# --------------------------------------------------------------------------- files: namespace

_MS_RDONLY, _MS_NOSUID, _MS_NODEV, _MS_REMOUNT, _MS_BIND = 1, 2, 4, 32, 4096
_MS_REC, _MS_PRIVATE = 16384, 1 << 18
_CLONE_NEWNS, _CLONE_NEWUSER, _CLONE_NEWNET, _CLONE_NEWIPC = 0x00020000, 0x10000000, 0x40000000, 0x08000000


def _mount(source, target, fstype, flags, data=None):
    enc = [None if v is None else os.fsencode(v) for v in (source, target, fstype, data)]
    _check(_libc.mount(enc[0], enc[1], enc[2], ctypes.c_ulong(flags), enc[3]), f"mount {target}")


def _apply_namespace(policy):
    uid, gid = os.getuid(), os.getgid()
    spaces = _CLONE_NEWNS | _CLONE_NEWNET | _CLONE_NEWIPC
    if _libc.unshare(spaces | _CLONE_NEWUSER) == 0:
        for name, text in (("setgroups", "deny"), ("uid_map", f"{uid} {uid} 1"), ("gid_map", f"{gid} {gid} 1")):
            with open(f"/proc/self/{name}", "w") as f:
                f.write(text)
    else:  # user namespaces are off: root can still make the other ones
        _check(_libc.unshare(spaces), "unshare")
    _mount(None, "/", None, _MS_REC | _MS_PRIVATE)
    run_dir = os.path.realpath(policy["run_dir"])
    root = os.path.join(run_dir, "root")
    os.mkdir(root)
    _mount("tmpfs", root, "tmpfs", _MS_NOSUID | _MS_NODEV, "size=1m,mode=755")

    def bind(source, at, writable=False):
        """Show ``source`` at the path ``at``. Not recursive: a file system mounted below it
        stays out, and where the kernel refuses that, so does the sandbox."""
        target = root + at
        if os.path.isdir(source):
            os.makedirs(target, exist_ok=True)
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            open(target, "w").close()
        _mount(source, target, None, _MS_BIND)
        if not writable:
            flags = os.statvfs(target).f_flag
            keep = sum(ms for st, ms in ((os.ST_NOSUID, _MS_NOSUID), (os.ST_NODEV, _MS_NODEV), (os.ST_NOEXEC, 8)) if flags & st)
            _mount(None, target, None, _MS_BIND | _MS_REMOUNT | _MS_RDONLY | keep)

    def covered(path):
        return any(path == r or path.startswith(r.rstrip("/") + "/") for r in shown)

    shown = []
    for path in sorted({os.path.realpath(p) for p in policy["read"] if os.path.exists(p)}, key=len):
        if not covered(path):
            bind(path, path)
            shown.append(path)
    for path in policy["read"]:  # the same places under the names they are used by
        real = os.path.realpath(path)
        if real == path or not os.path.exists(path) or covered(path):
            continue
        if os.path.islink(path):  # such as /lib -> /usr/lib
            os.makedirs(os.path.dirname(root + path), exist_ok=True)
            os.symlink(real, root + path)
        else:
            bind(real, path)
            shown.append(path)
    for path in (os.path.realpath(p) for p in policy["deny_read"]):
        if os.path.isdir(root + path):
            _mount("tmpfs", root + path, "tmpfs", _MS_RDONLY | _MS_NOSUID | _MS_NODEV, "size=4k,mode=000")
    bind("/dev/null", "/dev/null", writable=True)
    bind(run_dir, run_dir, writable=True)
    os.chdir(root)
    if _libc.syscall(ctypes.c_long(_arch()[1]["pivot_root"]), b".", b".") == 0:
        MNT_DETACH = 2
        _check(_libc.umount2(b".", MNT_DETACH), "umount2")  # the old root is gone
    else:  # an initial ramfs cannot be pivoted; move the new root over it instead
        MS_MOVE = 8192
        _mount(root, "/", None, MS_MOVE)
        _check(_libc.chroot(b"."), "chroot")
    os.chdir("/")
    _mount(None, "/", None, _MS_REMOUNT | _MS_BIND | _MS_RDONLY | _MS_NOSUID | _MS_NODEV)
    os.chdir(run_dir)


# --------------------------------------------------------------------------- entry points

LAYERS = {"landlock": _apply_landlock, "namespace": _apply_namespace}


def confine(policy):
    """Lock the calling process down. Raises OSError if any part cannot be applied."""
    _limit_resources(policy)
    if policy["layer"] == "namespace":
        _apply_namespace(policy)
        _no_new_privs()
    else:
        _no_new_privs()
        LAYERS[policy["layer"]](policy)
    _drop_capabilities()
    _apply_seccomp()


def main():
    policy_path, runner = sys.argv[1:3]
    with open(policy_path) as f:
        policy = json.load(f)
    with open(runner) as f:
        source = f.read()
    code = compile(source, runner, "exec")
    try:
        confine(policy)
    except (OSError, ValueError) as exc:
        print(f"sandbox not applied ({policy['layer']}): {exc}", flush=True)
        os._exit(1)
    # Written before any candidate code runs. Without this line the grader raises instead of
    # scoring: a machine problem must not look like a wrong test.
    os.write(policy["result_fd"], (CONFINED + "\n").encode())
    main_module = types.ModuleType("__main__")
    main_module.__file__ = runner
    sys.modules["__main__"] = main_module
    sys.argv = [runner]
    exec(code, main_module.__dict__)


if __name__ == "__main__":
    main()
