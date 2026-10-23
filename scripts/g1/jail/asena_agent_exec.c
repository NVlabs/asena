// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#if !defined(__aarch64__)
#error "agent-exec filters the aarch64 syscall ABI only (the Thor)"
#endif
#ifndef SRC_SHA
#define SRC_SHA "unknown"
#endif
#ifndef __NR_clone3
#define __NR_clone3 435
#endif
#ifndef CLONE_NEWCGROUP
#define CLONE_NEWCGROUP 0x02000000
#endif

#define EXIT_SETUP 126
#define CLONE_NS_FLAGS                                                                          \
    (CLONE_NEWNS | CLONE_NEWCGROUP | CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWUSER | CLONE_NEWPID | \
     CLONE_NEWNET)

#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define ARG0_LO (offsetof(struct seccomp_data, args[0]))
#else
#define ARG0_LO (offsetof(struct seccomp_data, args[0]) + 4)
#endif

#define RET(v) BPF_STMT(BPF_RET | BPF_K, (v))
#define DENY(nr, err) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (nr), 0, 1), RET(SECCOMP_RET_ERRNO | (err))
#define DENY_FAMILIES(nr)                                     \
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (nr), 0, 5),          \
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, ARG0_LO),          \
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_CAN, 2, 0),    \
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AF_PACKET, 1, 0), \
        RET(SECCOMP_RET_ALLOW), RET(SECCOMP_RET_ERRNO | EPERM)

static struct sock_filter filter[] = {
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_AARCH64, 1, 0),
    RET(SECCOMP_RET_KILL_PROCESS),
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
    DENY(__NR_io_uring_setup, ENOSYS),
    DENY(__NR_io_uring_enter, ENOSYS),
    DENY(__NR_io_uring_register, ENOSYS),
    DENY(__NR_bpf, EPERM),
    DENY(__NR_unshare, EPERM),
    DENY(__NR_setns, EPERM),
    DENY(__NR_clone3, ENOSYS),
    DENY_FAMILIES(__NR_socket),
    DENY_FAMILIES(__NR_socketpair),
    BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone, 0, 4),
    BPF_STMT(BPF_LD | BPF_W | BPF_ABS, ARG0_LO),
    BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_NS_FLAGS, 1, 0),
    RET(SECCOMP_RET_ALLOW),
    RET(SECCOMP_RET_ERRNO | EPERM),
    RET(SECCOMP_RET_ALLOW),
};

static const char *const rules[] = {
    "syscall from an architecture other than aarch64 -> kill process",
    "socket, socketpair with domain AF_CAN (29)     -> EPERM (low 32 bits of the domain)",
    "socket, socketpair with domain AF_PACKET (17)  -> EPERM (low 32 bits of the domain)",
    "io_uring_setup, io_uring_enter, io_uring_register -> ENOSYS",
    "bpf                                            -> EPERM",
    "unshare, setns                                 -> EPERM",
    "clone with any CLONE_NEW* flag                 -> EPERM",
    "clone3                                         -> ENOSYS",
    "anything else                                  -> allow",
};

static int describe(void)
{
    size_t i;

    printf("agent-exec: no_new_privs + seccomp filter, then execv /bin/bash with the "
           "caller's arguments; refuses uid 0; exits %d on any setup failure\n",
           EXIT_SETUP);
    for (i = 0; i < sizeof rules / sizeof rules[0]; i++)
        printf("rule: %s\n", rules[i]);
    printf("filter instructions: %u\n", (unsigned)(sizeof filter / sizeof filter[0]));
    printf("source sha256: %s\n", SRC_SHA);
    return 0;
}

int main(int argc, char **argv)
{
    struct sock_fprog prog = {
        .len = (unsigned short)(sizeof filter / sizeof filter[0]),
        .filter = filter,
    };

    if (argc == 2 && strcmp(argv[1], "--describe") == 0)
        return describe();
    if (argc < 1 || argv[0] == NULL) {
        fputs("agent-exec: refusing an empty argument vector\n", stderr);
        return EXIT_SETUP;
    }
    if (getuid() == 0 || geteuid() == 0) {
        fputs("agent-exec: refusing to run as root; sudo -u asena-agent runs it\n", stderr);
        return EXIT_SETUP;
    }
    if (prctl(PR_SET_NO_NEW_PRIVS, 1UL, 0UL, 0UL, 0UL) != 0) {
        perror("agent-exec: PR_SET_NO_NEW_PRIVS");
        return EXIT_SETUP;
    }
    if (prctl(PR_SET_SECCOMP, (unsigned long)SECCOMP_MODE_FILTER, &prog, 0UL, 0UL) != 0) {
        perror("agent-exec: PR_SET_SECCOMP");
        return EXIT_SETUP;
    }
    argv[0] = (char *)"bash";
    execv("/bin/bash", argv);
    perror("agent-exec: execv /bin/bash");
    return EXIT_SETUP;
}
