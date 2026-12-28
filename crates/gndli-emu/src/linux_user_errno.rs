// SPDX-License-Identifier: MIT OR Apache-2.0
//! Translation of generic Linux errno values into the MIPS errno numbering.
//!
//! [`crate::linux_user::LinuxUserEnv`] produces asm-generic errno values (shared by `x86`,
//! `arm`, `aarch64`, `riscv`, `ppc64`, and `loongarch64`). MIPS renumbers everything above
//! `ERANGE` (34) (`arch/mips/include/uapi/asm/errno.h`), so a MIPS guest must see e.g.
//! `ENOSYS = 89` instead of `38`.

/// Highest errno value shared verbatim by the generic and MIPS tables.
const SHARED_ERRNO_MAX: u64 = 34;

/// Map a positive asm-generic errno to the MIPS value (identity for shared/unknown values).
#[must_use]
pub(crate) const fn mips_errno(generic: u64) -> u64 {
    if generic <= SHARED_ERRNO_MAX {
        return generic;
    }
    match generic {
        35 => 45,    // EDEADLK
        36 => 78,    // ENAMETOOLONG
        37 => 46,    // ENOLCK
        38 => 89,    // ENOSYS
        39 => 93,    // ENOTEMPTY
        40 => 90,    // ELOOP
        42 => 35,    // ENOMSG
        43 => 36,    // EIDRM
        44 => 37,    // ECHRNG
        45 => 38,    // EL2NSYNC
        46 => 39,    // EL3HLT
        47 => 40,    // EL3RST
        48 => 41,    // ELNRNG
        49 => 42,    // EUNATCH
        50 => 43,    // ENOCSI
        51 => 44,    // EL2HLT
        52 => 50,    // EBADE
        53 => 51,    // EBADR
        54 => 52,    // EXFULL
        55 => 53,    // ENOANO
        56 => 54,    // EBADRQC
        57 => 55,    // EBADSLT
        72 => 74,    // EMULTIHOP
        74 => 77,    // EBADMSG
        75 => 79,    // EOVERFLOW
        76 => 80,    // ENOTUNIQ
        77 => 81,    // EBADFD
        78 => 82,    // EREMCHG
        79 => 83,    // ELIBACC
        80 => 84,    // ELIBBAD
        81 => 85,    // ELIBSCN
        82 => 86,    // ELIBMAX
        83 => 87,    // ELIBEXEC
        84 => 88,    // EILSEQ
        85 => 91,    // ERESTART
        86 => 92,    // ESTRPIPE
        87 => 94,    // EUSERS
        88 => 95,    // ENOTSOCK
        89 => 96,    // EDESTADDRREQ
        90 => 97,    // EMSGSIZE
        91 => 98,    // EPROTOTYPE
        92 => 99,    // ENOPROTOOPT
        93 => 120,   // EPROTONOSUPPORT
        94 => 121,   // ESOCKTNOSUPPORT
        95 => 122,   // EOPNOTSUPP
        96 => 123,   // EPFNOSUPPORT
        97 => 124,   // EAFNOSUPPORT
        98 => 125,   // EADDRINUSE
        99 => 126,   // EADDRNOTAVAIL
        100 => 127,  // ENETDOWN
        101 => 128,  // ENETUNREACH
        102 => 129,  // ENETRESET
        103 => 130,  // ECONNABORTED
        104 => 131,  // ECONNRESET
        105 => 132,  // ENOBUFS
        106 => 133,  // EISCONN
        107 => 134,  // ENOTCONN
        108 => 143,  // ESHUTDOWN
        109 => 144,  // ETOOMANYREFS
        110 => 145,  // ETIMEDOUT
        111 => 146,  // ECONNREFUSED
        112 => 147,  // EHOSTDOWN
        113 => 148,  // EHOSTUNREACH
        114 => 149,  // EALREADY
        115 => 150,  // EINPROGRESS
        116 => 151,  // ESTALE
        117 => 135,  // EUCLEAN
        118 => 137,  // ENOTNAM
        119 => 138,  // ENAVAIL
        120 => 139,  // EISNAM
        121 => 140,  // EREMOTEIO
        122 => 1133, // EDQUOT
        123 => 159,  // ENOMEDIUM
        124 => 160,  // EMEDIUMTYPE
        125 => 158,  // ECANCELED
        126 => 161,  // ENOKEY
        127 => 162,  // EKEYEXPIRED
        128 => 163,  // EKEYREVOKED
        129 => 164,  // EKEYREJECTED
        130 => 165,  // EOWNERDEAD
        131 => 166,  // ENOTRECOVERABLE
        132 => 167,  // ERFKILL
        133 => 168,  // EHWPOISON
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::mips_errno;

    #[test]
    fn shared_values_pass_through_and_renumbered_values_translate() {
        for e in 1..=34 {
            assert_eq!(mips_errno(e), e);
        }
        assert_eq!(mips_errno(38), 89, "ENOSYS");
        assert_eq!(mips_errno(36), 78, "ENAMETOOLONG");
        assert_eq!(mips_errno(40), 90, "ELOOP");
        assert_eq!(mips_errno(95), 122, "EOPNOTSUPP");
        assert_eq!(mips_errno(110), 145, "ETIMEDOUT");
        assert_eq!(mips_errno(122), 1133, "EDQUOT");
        assert_eq!(mips_errno(4000), 4000);
    }
}
