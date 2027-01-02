//! Integration tests for the clean-room RTL netlist simulator and Lattice ECP5 toolkit.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_system::bus::{BusError, BusRouter};
use gndli_system::fpga::{
    CMD_ISC_PROGRAM_DONE, CMD_ISC_PROGRAM_USERCODE, CMD_LSC_INIT_ADDRESS, CMD_LSC_PROG_INCR_CMP,
    CMD_LSC_PROG_INCR_RTI, CMD_LSC_RESET_CRC, CMD_LSC_WRITE_COMP_DIC, CMD_VERIFY_ID,
    CombinationalLoopHook, ECP5_PREAMBLE, Ecp5Bitstream, Ecp5Config, Ecp5DeviceId, Ecp5SspiDevice,
    FpgaError, FpgaMmioConfig, FpgaMmioPeripheral, FpgaMmioReg, FpgaRegAccess, RtlSim,
    SSPI_CMD_ISC_DISABLE, SSPI_CMD_ISC_ENABLE, SSPI_CMD_ISC_ERASE, SSPI_CMD_LSC_BITSTREAM_BURST,
    SSPI_CMD_LSC_CHECK_BUSY, SSPI_CMD_LSC_INIT_ADDRESS, SSPI_CMD_LSC_READ_STATUS, SSPI_CMD_READ_ID,
    SSPI_STATUS_DONE, UF2_BLOCK_SIZE, UF2_FLAG_FAMILY_ID_PRESENT, UF2_MAGIC_END, UF2_MAGIC_START0,
    UF2_MAGIC_START1, Uf2Image, YosysBit, YosysCell, YosysModule, YosysNetlist, YosysNetname,
    YosysParam, YosysPort, YosysPortDir, crc16_buypass, parse_yosys_param_bits,
    parse_yosys_param_u64,
};
use gndli_system::time::{ChipId, SimTime};
use gndli_system::trust::{AccessKind, BusTxn, SecurityState};

fn s(val: &str) -> YosysParam {
    YosysParam::Str(val.to_string())
}

fn n(id: u32) -> YosysBit {
    YosysBit::Net(id)
}

fn bus(start: u32, len: u32) -> Vec<YosysBit> {
    (start..start + len).map(n).collect()
}

fn add_port(m: &mut YosysModule, name: &str, dir: YosysPortDir, bits: Vec<YosysBit>) {
    let port = YosysPort {
        direction: dir,
        bits,
        offset: 0,
        signed: 0,
    };
    let _p = m.ports.insert(name.into(), port);
}

fn add_cell(
    m: &mut YosysModule,
    name: &str,
    ty: &str,
    params: &[(&str, YosysParam)],
    conns: &[(&str, Vec<YosysBit>)],
) {
    let parameters: BTreeMap<String, YosysParam> = params
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let connections: BTreeMap<String, Vec<YosysBit>> = conns
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let cell = YosysCell {
        hide_name: 0,
        cell_type: ty.to_string(),
        parameters,
        attributes: BTreeMap::new(),
        port_directions: BTreeMap::new(),
        connections,
    };
    let _c = m.cells.insert(name.into(), cell);
}

fn txn_read(addr: u64) -> BusTxn {
    BusTxn::cpu(
        ChipId(0),
        addr,
        4,
        AccessKind::Read,
        SecurityState::NonSecure,
        1,
    )
}

fn txn_write(addr: u64) -> BusTxn {
    BusTxn::cpu(
        ChipId(0),
        addr,
        4,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    )
}

#[test]
fn yosys_param_and_json_parsing() {
    assert_eq!(parse_yosys_param_u64(&s("00001001")).unwrap(), 9);
    assert_eq!(parse_yosys_param_u64(&s("0b1010_0101")).unwrap(), 0xA5);
    assert_eq!(parse_yosys_param_u64(&s("0x1a2B")).unwrap(), 0x1A2B);
    assert_eq!(parse_yosys_param_u64(&s("1 ")).unwrap(), 1);
    assert_eq!(parse_yosys_param_u64(&s("0 ")).unwrap(), 0);
    assert_eq!(parse_yosys_param_u64(&s("16'h00ff")).unwrap(), 0xFF);
    assert_eq!(parse_yosys_param_u64(&YosysParam::Uint(42)).unwrap(), 42);
    assert_eq!(parse_yosys_param_u64(&s("xxxx10")).unwrap(), 2);

    let bits = parse_yosys_param_bits(&s("0x05"), 8).unwrap();
    assert_eq!(
        bits,
        vec![true, false, true, false, false, false, false, false]
    );

    let json = r#"{
        "creator": "test",
        "modules": {
            "top": {
                "attributes": { "top": "00000000000000000000000000000001" },
                "ports": {
                    "a": { "direction": "input", "bits": [2, 3] },
                    "sel": { "direction": "input", "bits": [5] },
                    "y": { "direction": "output", "bits": [6] }
                },
                "cells": {
                    "u_scope": { "type": "$scopeinfo", "parameters": {}, "connections": {} },
                    "u_and": {
                        "type": "LUT4",
                        "parameters": { "INIT": "0000000000001000" },
                        "connections": { "A": [2], "B": [3], "C": ["0"], "D": ["0"], "Z": [4] }
                    },
                    "u_mux": {
                        "type": "PFUMX",
                        "parameters": {},
                        "connections": { "ALUT": [4], "BLUT": ["1"], "C0": [5], "Z": [6] }
                    }
                },
                "netnames": { "out_sig": { "bits": [6] } }
            }
        }
    }"#;
    let nl = YosysNetlist::from_json_str(json).unwrap();
    let (name, _m) = nl.top_module().unwrap();
    assert_eq!(name, "top");

    let mut sim = RtlSim::from_netlist(&nl).unwrap();
    assert_eq!(sim.comb_loop_cell_count(), 0);
    sim.set_input("sel", 1).unwrap();
    for a in 0u64..4 {
        sim.set_input("a", a).unwrap();
        assert_eq!(sim.get_output("y").unwrap(), u64::from(a == 3));
        assert_eq!(sim.read_net_by_name("out_sig").unwrap(), vec![a == 3]);
    }
    sim.set_input("sel", 0).unwrap();
    sim.set_input("a", 0).unwrap();
    assert_eq!(sim.get_output("y").unwrap(), 1);
}

#[test]
fn ccu2c_4bit_ripple_adder() {
    // C=1, D=1 selects nibble 3 (A ^ B = 0x6); LUT2 nibble 0 = A & B = 0x8 -> INIT = 0x6008.
    let mut m = YosysModule::default();
    add_port(&mut m, "a", YosysPortDir::Input, bus(2, 4));
    add_port(&mut m, "b", YosysPortDir::Input, bus(6, 4));
    add_port(&mut m, "cin", YosysPortDir::Input, vec![n(10)]);
    let sum_bits = vec![n(11), n(12), n(13), n(14), n(16)];
    add_port(&mut m, "sum", YosysPortDir::Output, sum_bits);
    let params = [
        ("INIT0", s("0x6008")),
        ("INIT1", s("0x6008")),
        ("INJECT1_0", s("NO")),
        ("INJECT1_1", s("NO")),
    ];
    struct SlicePins {
        cin: u32,
        a0: u32,
        b0: u32,
        a1: u32,
        b1: u32,
        s0: u32,
        s1: u32,
        cout: u32,
    }
    let slices = [
        SlicePins {
            cin: 10,
            a0: 2,
            b0: 6,
            a1: 3,
            b1: 7,
            s0: 11,
            s1: 12,
            cout: 15,
        },
        SlicePins {
            cin: 15,
            a0: 4,
            b0: 8,
            a1: 5,
            b1: 9,
            s0: 13,
            s1: 14,
            cout: 16,
        },
    ];
    for (idx, p) in slices.iter().enumerate() {
        let one = vec![YosysBit::One];
        let conns = [
            ("CIN", vec![n(p.cin)]),
            ("A0", vec![n(p.a0)]),
            ("B0", vec![n(p.b0)]),
            ("C0", one.clone()),
            ("D0", one.clone()),
            ("A1", vec![n(p.a1)]),
            ("B1", vec![n(p.b1)]),
            ("C1", one.clone()),
            ("D1", one),
            ("S0", vec![n(p.s0)]),
            ("S1", vec![n(p.s1)]),
            ("COUT", vec![n(p.cout)]),
        ];
        add_cell(&mut m, &format!("c{idx}"), "CCU2C", &params, &conns);
    }

    let mut sim = RtlSim::from_module(&m).unwrap();
    for a in 0u64..16 {
        for b in 0u64..16 {
            for cin in 0u64..2 {
                sim.set_input_deferred("a", a).unwrap();
                sim.set_input_deferred("b", b).unwrap();
                sim.set_input("cin", cin).unwrap();
                assert_eq!(sim.get_output("sum").unwrap(), a + b + cin);
            }
        }
    }
}

#[test]
fn trellis_ff_async_sync_set_reset_and_double_buffer() {
    let mut m = YosysModule::default();
    for (name, id) in [("clk", 2), ("d", 3), ("ce", 4), ("lsr", 5)] {
        add_port(&mut m, name, YosysPortDir::Input, vec![n(id)]);
    }
    let outs = [("q_ar", 6), ("q_as", 7), ("q_sr", 8), ("q_p2", 9)];
    for (name, id) in outs {
        add_port(&mut m, name, YosysPortDir::Output, vec![n(id)]);
    }
    let ff_conns = |di: u32, q: u32| {
        vec![
            ("CLK", vec![n(2)]),
            ("DI", vec![n(di)]),
            ("CE", vec![n(4)]),
            ("LSR", vec![n(5)]),
            ("Q", vec![n(q)]),
        ]
    };
    let specs = [
        ("ff0", "CE", "ASYNC", "RESET", 3, 6),
        ("ff1", "1 ", "ASYNC", "SET", 3, 7),
        ("ff2", "CE", "LSR_OVER_CE", "RESET", 3, 8),
        ("ffp", "1 ", "LSR_OVER_CE", "RESET", 6, 9),
    ];
    for (name, ce, sr, rs, di, q) in specs {
        let p = [
            ("CEMUX", s(ce)),
            ("SRMODE", s(sr)),
            ("REGSET", s(rs)),
            ("GSR", s("DISABLED")),
        ];
        add_cell(&mut m, name, "TRELLIS_FF", &p, &ff_conns(di, q));
    }

    let mut sim = RtlSim::from_module(&m).unwrap();
    assert!(!sim.get_output_bit("q_ar", 0).unwrap());
    assert!(sim.get_output_bit("q_as", 0).unwrap());
    assert!(!sim.get_output_bit("q_sr", 0).unwrap());

    sim.set_input_bit("d", 0, true).unwrap();
    sim.set_input_bit("ce", 0, true).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    assert!(sim.get_output_bit("q_ar", 0).unwrap());
    assert!(sim.get_output_bit("q_sr", 0).unwrap());
    assert!(!sim.get_output_bit("q_p2", 0).unwrap());

    sim.set_input_bit("d", 0, false).unwrap();
    sim.set_input_bit("ce", 0, false).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    assert!(sim.get_output_bit("q_ar", 0).unwrap());
    assert!(!sim.get_output_bit("q_as", 0).unwrap());
    assert!(sim.get_output_bit("q_p2", 0).unwrap());

    // Async LSR acts immediately; LSR_OVER_CE waits for clock and overrides CE=0.
    sim.set_input_bit("lsr", 0, true).unwrap();
    assert!(!sim.get_output_bit("q_ar", 0).unwrap());
    assert!(sim.get_output_bit("q_as", 0).unwrap());
    assert!(sim.get_output_bit("q_sr", 0).unwrap());
    sim.step_clock_posedge("clk").unwrap();
    assert!(!sim.get_output_bit("q_sr", 0).unwrap());
}

fn build_dp16kd_test(dw_a: u64, dw_b: u64, wm_a: &str, init0: &str) -> RtlSim {
    let mut m = YosysModule::default();
    add_port(&mut m, "clk", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut m, "wea", YosysPortDir::Input, vec![n(3)]);
    add_port(&mut m, "ada", YosysPortDir::Input, bus(10, 14));
    add_port(&mut m, "adb", YosysPortDir::Input, bus(30, 14));
    add_port(&mut m, "dia", YosysPortDir::Input, bus(50, 18));
    add_port(&mut m, "dib", YosysPortDir::Input, bus(70, 18));
    add_port(&mut m, "doa", YosysPortDir::Output, bus(90, 18));
    add_port(&mut m, "dob", YosysPortDir::Output, bus(110, 18));

    let mut conns = BTreeMap::new();
    for (k, v) in [
        ("CLKA", n(2)),
        ("CLKB", n(2)),
        ("CEA", YosysBit::One),
        ("CEB", YosysBit::One),
        ("OCEA", YosysBit::One),
        ("OCEB", YosysBit::One),
        ("WEA", n(3)),
    ] {
        let _i = conns.insert(k.into(), vec![v]);
    }
    for i in 0..14u32 {
        let _i = conns.insert(format!("ADA{i}"), vec![n(10 + i)]);
        let _i = conns.insert(format!("ADB{i}"), vec![n(30 + i)]);
    }
    for i in 0..18u32 {
        let _i = conns.insert(format!("DIA{i}"), vec![n(50 + i)]);
        let _i = conns.insert(format!("DIB{i}"), vec![n(70 + i)]);
        let _i = conns.insert(format!("DOA{i}"), vec![n(90 + i)]);
        let _i = conns.insert(format!("DOB{i}"), vec![n(110 + i)]);
    }
    let params = BTreeMap::from([
        ("DATA_WIDTH_A".into(), YosysParam::Uint(dw_a)),
        ("DATA_WIDTH_B".into(), YosysParam::Uint(dw_b)),
        ("WRITEMODE_A".into(), s(wm_a)),
        ("WRITEMODE_B".into(), s("NORMAL")),
        ("INITVAL_00".into(), s(init0)),
    ]);
    let cell = YosysCell {
        hide_name: 0,
        cell_type: "DP16KD".into(),
        parameters: params,
        attributes: BTreeMap::new(),
        port_directions: BTreeMap::new(),
        connections: conns,
    };
    let _c = m.cells.insert("ram".into(), cell);
    RtlSim::from_module(&m).unwrap()
}

#[test]
fn dp16kd_initval_and_all_widths_and_writemodes() {
    // 20-bit group 0: lo 9-bit = 0x1A5, hi 9-bit = 0x05A -> w18 = 0x0B5A5.
    let init0 = "0x0B5A5";
    let mut sim = build_dp16kd_test(9, 9, "READBEFOREWRITE", init0);
    assert_eq!(sim.bram_count(), 1);
    assert_eq!(&sim.bram_read_bytes(0).unwrap()[..2], &[0xA5, 0x5A]);

    sim.set_input_deferred("ada", 0).unwrap();
    sim.set_input_deferred("dia", 0x123).unwrap();
    sim.set_input("wea", 1).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    assert_eq!(sim.get_output("doa").unwrap() & 0x1FF, 0x1A5);
    sim.set_input("wea", 0).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    assert_eq!(sim.get_output("doa").unwrap() & 0x1FF, 0x123);

    let mut sim_n = build_dp16kd_test(9, 9, "NORMAL", init0);
    sim_n.set_input_deferred("ada", 1 << 3).unwrap();
    sim_n.step_clock_posedge("clk").unwrap();
    assert_eq!(sim_n.get_output("doa").unwrap() & 0x1FF, 0x05A);
    sim_n.set_input_deferred("dia", 0x1FF).unwrap();
    sim_n.set_input("wea", 1).unwrap();
    sim_n.step_clock_posedge("clk").unwrap();
    assert_eq!(sim_n.get_output("doa").unwrap() & 0x1FF, 0x05A);

    let mut s1 = build_dp16kd_test(1, 1, "NORMAL", init0);
    s1.step_clock_posedge("clk").unwrap();
    assert_eq!(s1.get_output("doa").unwrap() & 1, 1);
    s1.set_input("ada", 8).unwrap();
    s1.step_clock_posedge("clk").unwrap();
    assert_eq!(s1.get_output("doa").unwrap() & 1, 0);

    let mut s2 = build_dp16kd_test(2, 2, "NORMAL", init0);
    s2.set_input("ada", 2).unwrap();
    s2.step_clock_posedge("clk").unwrap();
    assert_eq!(s2.get_output("doa").unwrap() & 3, (0xA5 >> 2) & 3);

    let mut s4 = build_dp16kd_test(4, 4, "WRITETHROUGH", init0);
    s4.set_input_deferred("ada", 4).unwrap();
    s4.set_input_deferred("dia", 0xD).unwrap();
    s4.set_input("wea", 1).unwrap();
    s4.step_clock_posedge("clk").unwrap();
    assert_eq!(s4.get_output("doa").unwrap() & 0xF, 0xD);

    let mut s18 = build_dp16kd_test(18, 18, "WRITETHROUGH", init0);
    s18.set_input_deferred("ada", 0b01).unwrap();
    s18.set_input_deferred("dia", (0x1FF << 9) | 0x077).unwrap();
    s18.set_input("wea", 1).unwrap();
    s18.step_clock_posedge("clk").unwrap();
    assert_eq!(s18.get_output("doa").unwrap(), (0x05A << 9) | 0x077);

    let mut s36 = build_dp16kd_test(36, 36, "NORMAL", "0x0");
    s36.set_input_deferred("ada", (3 << 5) | 0b1011).unwrap();
    s36.set_input_deferred("dia", (0x022 << 9) | 0x011).unwrap();
    s36.set_input_deferred("dib", (0x044 << 9) | 0x033).unwrap();
    s36.set_input("wea", 1).unwrap();
    s36.step_clock_posedge("clk").unwrap();
    s36.set_input_deferred("wea", 0).unwrap();
    s36.set_input("adb", 3 << 5).unwrap();
    s36.step_clock_posedge("clk").unwrap();
    assert_eq!(s36.get_output("doa").unwrap(), (0x022 << 9) | 0x011);
    assert_eq!(s36.get_output("dob").unwrap(), 0x044 << 9);
}

#[test]
fn dpr16x4_and_mult18x18d() {
    let mut m = YosysModule::default();
    add_port(&mut m, "wck", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut m, "wre", YosysPortDir::Input, vec![n(3)]);
    add_port(&mut m, "wad", YosysPortDir::Input, bus(4, 4));
    add_port(&mut m, "di", YosysPortDir::Input, bus(8, 4));
    add_port(&mut m, "rad", YosysPortDir::Input, bus(12, 4));
    add_port(&mut m, "dout", YosysPortDir::Output, bus(16, 4));
    add_cell(
        &mut m,
        "dpr",
        "TRELLIS_DPR16X4",
        &[("INITVAL", s("0x00000000000000B0"))],
        &[
            ("WCK", vec![n(2)]),
            ("WRE", vec![n(3)]),
            ("WAD", bus(4, 4)),
            ("DI", bus(8, 4)),
            ("RAD", bus(12, 4)),
            ("DO", bus(16, 4)),
        ],
    );
    let mut sim = RtlSim::from_module(&m).unwrap();
    sim.set_input("rad", 1).unwrap();
    assert_eq!(sim.get_output("dout").unwrap(), 0xB);
    sim.set_input_deferred("wad", 5).unwrap();
    sim.set_input_deferred("di", 0x9).unwrap();
    sim.set_input("wre", 1).unwrap();
    sim.step_clock_posedge("wck").unwrap();
    sim.set_input("rad", 5).unwrap();
    assert_eq!(sim.get_output("dout").unwrap(), 0x9);

    let mut mm = YosysModule::default();
    add_port(&mut mm, "a", YosysPortDir::Input, bus(10, 18));
    add_port(&mut mm, "b", YosysPortDir::Input, bus(30, 18));
    add_port(&mut mm, "sa", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut mm, "p", YosysPortDir::Output, bus(50, 36));
    let mut conns = BTreeMap::from([("SIGNEDA".into(), vec![n(2)])]);
    for i in 0..18u32 {
        let _i = conns.insert(format!("A{i}"), vec![n(10 + i)]);
        let _i = conns.insert(format!("B{i}"), vec![n(30 + i)]);
    }
    for i in 0..36u32 {
        let _i = conns.insert(format!("P{i}"), vec![n(50 + i)]);
    }
    let cell = YosysCell {
        hide_name: 0,
        cell_type: "MULT18X18D".into(),
        parameters: BTreeMap::new(),
        attributes: BTreeMap::new(),
        port_directions: BTreeMap::new(),
        connections: conns,
    };
    let _c = mm.cells.insert("mul".into(), cell);
    let mut msim = RtlSim::from_module(&mm).unwrap();
    msim.set_input_deferred("a", 0x3_FFFF).unwrap();
    msim.set_input_deferred("b", 7).unwrap();
    msim.set_input("sa", 0).unwrap();
    assert_eq!(msim.get_output("p").unwrap(), 0x3_FFFF * 7);
    msim.set_input("sa", 1).unwrap();
    let expected = ((-7i64) as u64) & 0xF_FFFF_FFFF;
    assert_eq!(msim.get_output("p").unwrap(), expected);
}

#[test]
fn ehxplll_tbuf_open_drain_and_ring_oscillator() {
    let mut m = YosysModule::default();
    add_port(&mut m, "clki", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut m, "rst", YosysPortDir::Input, vec![n(3)]);
    add_port(&mut m, "lock", YosysPortDir::Output, vec![n(4)]);
    add_port(&mut m, "q", YosysPortDir::Output, vec![n(6)]);
    add_cell(
        &mut m,
        "pll",
        "EHXPLLL",
        &[
            ("CLKI_DIV", YosysParam::Uint(1)),
            ("CLKFB_DIV", YosysParam::Uint(3)),
            ("PLLRST_ENA", s("ENABLED")),
        ],
        &[
            ("CLKI", vec![n(2)]),
            ("RST", vec![n(3)]),
            ("ENCLKOP", vec![YosysBit::One]),
            ("CLKOP", vec![n(5)]),
            ("LOCK", vec![n(4)]),
        ],
    );
    let not_c = [("A", vec![n(6)]), ("Y", vec![n(7)])];
    add_cell(&mut m, "inv", "$_NOT_", &[], &not_c);
    let ff_c = [("CLK", vec![n(5)]), ("DI", vec![n(7)]), ("Q", vec![n(6)])];
    add_cell(&mut m, "ff", "TRELLIS_FF", &[("CEMUX", s("1 "))], &ff_c);

    let mut sim = RtlSim::from_module(&m).unwrap();
    sim.set_input_bit("rst", 0, true).unwrap();
    sim.step_clock_posedge("clki").unwrap();
    assert!(!sim.get_output_bit("lock", 0).unwrap());
    sim.set_input_bit("rst", 0, false).unwrap();
    sim.step_clock_posedge("clki").unwrap();
    assert!(sim.get_output_bit("lock", 0).unwrap());
    assert!(sim.get_output_bit("q", 0).unwrap());
    sim.drive_pll_lock(false);
    assert!(!sim.get_output_bit("lock", 0).unwrap());

    let mut tm = YosysModule::default();
    add_port(&mut tm, "oe", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut tm, "sda", YosysPortDir::Inout, vec![n(3)]);
    add_port(&mut tm, "obs", YosysPortDir::Output, vec![n(4)]);
    let tb_c = [
        ("A", vec![YosysBit::Zero]),
        ("E", vec![n(2)]),
        ("Y", vec![n(3)]),
    ];
    add_cell(&mut tm, "tb", "$_TBUF_", &[], &tb_c);
    add_cell(
        &mut tm,
        "buf",
        "$_BUF_",
        &[],
        &[("A", vec![n(3)]), ("Y", vec![n(4)])],
    );
    let mut tsim = RtlSim::from_module(&tm).unwrap();
    tsim.set_inout_pull("sda", 0, false, true).unwrap();
    assert!(tsim.get_output_bit("obs", 0).unwrap());
    tsim.set_input_bit("oe", 0, true).unwrap();
    assert!(!tsim.get_output_bit("obs", 0).unwrap());
    tsim.set_input_bit("oe", 0, false).unwrap();
    tsim.set_inout_pull("sda", 0, true, true).unwrap();
    assert!(!tsim.get_output_bit("obs", 0).unwrap());
    tsim.set_input_bit("sda", 0, true).unwrap();
    assert!(tsim.get_output_bit("obs", 0).unwrap());

    struct FixedHook(bool);
    impl CombinationalLoopHook for FixedHook {
        fn sample(&mut self, _cycle: u64, loop_id: u32) -> Option<bool> {
            assert_eq!(loop_id, 0);
            Some(self.0)
        }
    }
    let mut rm = YosysModule::default();
    add_port(&mut rm, "out", YosysPortDir::Output, vec![n(5)]);
    for (name, inp, outp) in [("l0", 4, 2), ("l1", 2, 3), ("l2", 3, 4), ("down", 2, 5)] {
        let z = vec![YosysBit::Zero];
        let c = [
            ("A", vec![n(inp)]),
            ("B", z.clone()),
            ("C", z.clone()),
            ("D", z),
            ("Z", vec![n(outp)]),
        ];
        add_cell(&mut rm, name, "LUT4", &[("INIT", s("0x5555"))], &c);
    }
    let mut rsim = RtlSim::from_module(&rm).unwrap();
    assert_eq!(rsim.comb_loop_cell_count(), 3);
    rsim.eval_comb();
    rsim.set_loop_hook(Some(Box::new(FixedHook(true))));
    rsim.eval_comb();
    assert!(!rsim.get_output_bit("out", 0).unwrap());
}

#[test]
fn snapshot_restore_digest_and_mmio_peripheral() {
    let mut m = YosysModule::default();
    add_port(&mut m, "clk", YosysPortDir::Input, vec![n(2)]);
    add_port(&mut m, "din", YosysPortDir::Input, bus(3, 2));
    add_port(&mut m, "qout", YosysPortDir::Output, bus(5, 2));
    let nn = YosysNetname {
        bits: bus(5, 2),
        ..YosysNetname::default()
    };
    let _nn = m.netnames.insert("q_reg".into(), nn);
    for i in 0u32..2 {
        let c = [
            ("C", vec![n(2)]),
            ("D", vec![n(3 + i)]),
            ("Q", vec![n(5 + i)]),
        ];
        add_cell(&mut m, &format!("ff{i}"), "$_DFF_P_", &[], &c);
    }
    let mut sim = RtlSim::from_module(&m).unwrap();
    sim.set_input("din", 2).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    let snap = sim.snapshot().unwrap();
    let digest = sim.state_digest();

    sim.set_input("din", 1).unwrap();
    sim.step_clock_posedge("clk").unwrap();
    assert_ne!(sim.state_digest(), digest);
    sim.restore(&snap).unwrap();
    assert_eq!(sim.get_output("qout").unwrap(), 2);
    assert_eq!(sim.state_digest(), digest);
    assert_eq!(sim.read_net_u64("q_reg").unwrap(), 2);

    let cfg = FpgaMmioConfig {
        name: "rtl_reg".into(),
        size: 0x100,
        regs: vec![
            FpgaMmioReg {
                offset: 0x00,
                port: "din".into(),
                width_bytes: 4,
                access: FpgaRegAccess::ReadWrite,
            },
            FpgaMmioReg {
                offset: 0x04,
                port: "clk".into(),
                width_bytes: 4,
                access: FpgaRegAccess::ClockPulse,
            },
            FpgaMmioReg {
                offset: 0x08,
                port: "qout".into(),
                width_bytes: 4,
                access: FpgaRegAccess::ReadOnly,
            },
        ],
        tick_clock_port: Some("clk".into()),
        tick_period_ps: 1_000,
    };
    let mut bus = BusRouter::new();
    bus.map(0x1000, Box::new(FpgaMmioPeripheral::new(sim, cfg).unwrap()))
        .unwrap();
    bus.write_u32(txn_write(0x1000), 3).unwrap();
    bus.write_u32(txn_write(0x1004), 1).unwrap();
    assert_eq!(bus.read_u32(txn_read(0x1008)).unwrap(), 3);
    assert_eq!(
        bus.write_u32(txn_write(0x1008), 0),
        Err(BusError::ReadOnly { addr: 0x08 })
    );

    let p_snap = bus.device_at(0x1000).unwrap().snapshot().unwrap();
    bus.write_u32(txn_write(0x1000), 1).unwrap();
    bus.tick_all(SimTime::from_ns(1)).unwrap();
    assert_eq!(bus.read_u32(txn_read(0x1008)).unwrap(), 1);
    bus.device_at_mut(0x1000).unwrap().restore(&p_snap).unwrap();
    assert_eq!(bus.read_u32(txn_read(0x1008)).unwrap(), 3);
}

fn build_synthetic_ecp5_bit(device: Ecp5DeviceId, compressed: bool, frames: u16) -> Vec<u8> {
    let geom = device.geometry().unwrap();
    let mut out = vec![0xFF, 0x00];
    out.extend_from_slice(b"Synthetic test bitstream");
    out.extend_from_slice(&[0x00, 0xFF]);
    out.extend_from_slice(&ECP5_PREAMBLE);
    out.extend_from_slice(&[CMD_LSC_RESET_CRC, 0, 0, 0]);
    let mut crc = 0u16;
    let push = |buf: &mut Vec<u8>, crc: &mut u16, bytes: &[u8]| {
        buf.extend_from_slice(bytes);
        *crc = crc16_buypass(*crc, bytes);
    };
    push(&mut out, &mut crc, &[CMD_VERIFY_ID, 0, 0, 0]);
    push(&mut out, &mut crc, &device.idcode().to_be_bytes());
    push(&mut out, &mut crc, &[CMD_LSC_INIT_ADDRESS, 0, 0, 0]);
    let cnt = frames.to_be_bytes();
    let payload = if compressed {
        push(&mut out, &mut crc, &[CMD_LSC_WRITE_COMP_DIC, 0, 0, 0]);
        push(
            &mut out,
            &mut crc,
            &[0x14, 0xA0, 0x11, 0x05, 0x50, 0x06, 0x60, 0x18],
        );
        push(
            &mut out,
            &mut crc,
            &[CMD_LSC_PROG_INCR_CMP, 0x91, cnt[0], cnt[1]],
        );
        vec![0u8; geom.compressed_frame_bytes() / 8]
    } else {
        push(
            &mut out,
            &mut crc,
            &[CMD_LSC_PROG_INCR_RTI, 0x91, cnt[0], cnt[1]],
        );
        vec![0xA5u8; geom.raw_frame_bytes()]
    };
    for _ in 0..frames {
        push(&mut out, &mut crc, &payload);
        out.extend_from_slice(&crc.to_be_bytes());
        crc = 0;
        push(&mut out, &mut crc, &[0xFF]);
    }
    push(&mut out, &mut crc, &[CMD_ISC_PROGRAM_USERCODE, 0x80, 0, 0]);
    push(&mut out, &mut crc, &0xDEAD_BEEFu32.to_be_bytes());
    out.extend_from_slice(&crc.to_be_bytes());
    out.extend_from_slice(&[CMD_ISC_PROGRAM_DONE, 0, 0, 0]);
    out
}

#[test]
fn ecp5_bitstream_and_sspi_and_config() {
    let bit_cmp = build_synthetic_ecp5_bit(Ecp5DeviceId::Lfe5u25f, true, 2);
    let parsed = Ecp5Bitstream::parse(&bit_cmp).unwrap();
    assert_eq!(parsed.device, Some(Ecp5DeviceId::Lfe5u25f));
    assert_eq!(parsed.frame_count, 2);
    assert_eq!(parsed.usercode, Some(0xDEAD_BEEF));
    assert!(parsed.done_seen && parsed.compressed);
    assert_eq!(parsed.crc_checks_passed, 3);
    assert_eq!(parsed.frame(0).unwrap().len(), 74);

    let bit_rti = build_synthetic_ecp5_bit(Ecp5DeviceId::Lfe5u25f, false, 1);
    let parsed_rti = Ecp5Bitstream::parse(&bit_rti).unwrap();
    assert!(parsed_rti.frame(0).unwrap().iter().all(|&b| b == 0xA5));

    let mut bad_crc = bit_cmp.clone();
    let idx = bad_crc.len() - 6;
    bad_crc[idx] ^= 1;
    assert!(matches!(
        Ecp5Bitstream::parse(&bad_crc),
        Err(FpgaError::BitstreamCrc { .. })
    ));
    assert!(matches!(
        Ecp5Bitstream::parse(&[0xFF; 16]),
        Err(FpgaError::Bitstream(_))
    ));

    let mut sspi = Ecp5SspiDevice::new(Ecp5DeviceId::Lfe5u25f);
    let id = sspi.transfer(&[SSPI_CMD_READ_ID, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        u32::from_be_bytes([id[4], id[5], id[6], id[7]]),
        0x4111_1043
    );
    let _r = sspi.transfer(&[SSPI_CMD_ISC_ENABLE, 0, 0, 0]);
    let _r = sspi.transfer(&[SSPI_CMD_ISC_ERASE, 0, 0, 0]);
    let busy = sspi.transfer(&[SSPI_CMD_LSC_CHECK_BUSY, 0, 0, 0, 0]);
    assert_eq!(busy[4], 0);
    assert!(!sspi.fail());
    let _r = sspi.transfer(&[SSPI_CMD_LSC_INIT_ADDRESS, 0, 0, 0]);
    sspi.cs_assert();
    for b in [SSPI_CMD_LSC_BITSTREAM_BURST, 0, 0, 0] {
        let _m = sspi.transfer_byte(b);
    }
    for &b in &bit_cmp {
        let _m = sspi.transfer_byte(b);
    }
    sspi.cs_deassert();
    let _r = sspi.transfer(&[SSPI_CMD_ISC_DISABLE, 0, 0, 0]);
    let st = sspi.transfer(&[SSPI_CMD_LSC_READ_STATUS, 0, 0, 0, 0, 0, 0, 0]);
    assert_ne!(
        u32::from_be_bytes([st[4], st[5], st[6], st[7]]) & SSPI_STATUS_DONE,
        0
    );
    assert_eq!(sspi.loaded_bitstream(), Some(bit_cmp.as_slice()));

    let snap = sspi.snapshot().unwrap();
    sspi.set_programn(false);
    assert!(!sspi.done() && !sspi.initn());
    sspi.set_programn(true);
    sspi.restore(&snap).unwrap();
    assert!(sspi.done());

    let text = ".device LFE5U-25F\n.comment ok\n.tile CIB_R1C1:CIB\nenum: K V\narc: A B\nword: W 10\nunknown: F0B0\n.bram_init 11\n063 07c\n";
    let cfg = Ecp5Config::parse(text).unwrap();
    assert_eq!(cfg.tile_enum("CIB_R1C1", "K"), Some("V"));
    assert_eq!(cfg.bram_inits.get(&11).unwrap(), &vec![0x063, 0x07C]);
}

fn make_uf2_block(addr: u32, data: &[u8], fam: Option<u32>, no: u32, total: u32) -> Vec<u8> {
    let mut b = vec![0u8; UF2_BLOCK_SIZE];
    b[0..4].copy_from_slice(&UF2_MAGIC_START0.to_le_bytes());
    b[4..8].copy_from_slice(&UF2_MAGIC_START1.to_le_bytes());
    let flags = if fam.is_some() {
        UF2_FLAG_FAMILY_ID_PRESENT
    } else {
        0
    };
    b[8..12].copy_from_slice(&flags.to_le_bytes());
    b[12..16].copy_from_slice(&addr.to_le_bytes());
    b[16..20].copy_from_slice(&(data.len() as u32).to_le_bytes());
    b[20..24].copy_from_slice(&no.to_le_bytes());
    b[24..28].copy_from_slice(&total.to_le_bytes());
    b[28..32].copy_from_slice(&fam.unwrap_or(0).to_le_bytes());
    b[32..32 + data.len()].copy_from_slice(data);
    b[508..512].copy_from_slice(&UF2_MAGIC_END.to_le_bytes());
    b
}

#[test]
fn uf2_parse_segments_and_family_filter() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&make_uf2_block(0x1000, b"ABCD", Some(0xE48B_FF59), 0, 3));
    raw.extend_from_slice(&make_uf2_block(0x1004, b"EFGH", Some(0xE48B_FF59), 1, 3));
    raw.extend_from_slice(&make_uf2_block(0x2000, b"XY", Some(0x1111_2222), 2, 3));
    let img = Uf2Image::parse(&raw).unwrap();
    assert_eq!(img.segments().len(), 2);
    assert_eq!(img.read_range(0x1002, 4), Some(b"CDEF".to_vec()));
    assert_eq!(img.filter_family(0xE48B_FF59).blocks.len(), 2);
    let mut bad = raw;
    bad[0] ^= 0xFF;
    assert!(matches!(Uf2Image::parse(&bad), Err(FpgaError::Uf2(_))));
}

fn add_pins(
    m: &mut YosysModule,
    name: &str,
    ty: &str,
    params: &[(&str, YosysParam)],
    conns: &[(&str, YosysBit)],
) {
    let vec_conns: Vec<(&str, Vec<YosysBit>)> = conns.iter().map(|&(k, b)| (k, vec![b])).collect();
    add_cell(m, name, ty, params, &vec_conns);
}

#[test]
fn event_driven_vs_full_pass_equivalence_all_primitives() {
    struct CyclePureHook;
    impl CombinationalLoopHook for CyclePureHook {
        fn sample(&mut self, cycle: u64, loop_id: u32) -> Option<bool> {
            if (cycle + u64::from(loop_id)).is_multiple_of(5) {
                return None;
            }
            let h = cycle
                .wrapping_add(u64::from(loop_id).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            Some(((h ^ (h >> 31)) & 1) != 0)
        }
    }

    let mut m = YosysModule::default();
    let z = YosysBit::Zero;
    let o = YosysBit::One;
    for (name, id) in [
        ("clk", 2),
        ("rst", 3),
        ("ce", 4),
        ("we", 5),
        ("oce", 6),
        ("gsr", 7),
        ("ts_oe", 18),
    ] {
        add_port(&mut m, name, YosysPortDir::Input, vec![n(id)]);
    }
    add_port(&mut m, "din", YosysPortDir::Input, bus(10, 4));
    add_port(&mut m, "addr", YosysPortDir::Input, bus(14, 4));
    add_port(&mut m, "io_pin", YosysPortDir::Inout, vec![n(19)]);
    add_port(&mut m, "obs", YosysPortDir::Output, bus(200, 12));

    add_pins(&mut m, "u_gsr", "GSR", &[], &[("GSR", n(7))]);
    let pll_p = [
        ("CLKI_DIV", YosysParam::Uint(1)),
        ("CLKFB_DIV", YosysParam::Uint(2)),
        ("PLLRST_ENA", s("ENABLED")),
    ];
    let pll_c = [
        ("CLKI", n(2)),
        ("RST", n(3)),
        ("ENCLKOP", o),
        ("CLKOP", n(20)),
        ("LOCK", n(21)),
        ("REFCLK", n(22)),
    ];
    add_pins(&mut m, "u_pll", "EHXPLLL", &pll_p, &pll_c);
    let osc_p = [("DIV", YosysParam::Uint(4))];
    add_pins(&mut m, "u_oscg", "OSCG", &osc_p, &[("OSC", n(23))]);

    // Lowered gates: LUT2, INV, VHI, VLO, PFUMX, L6MUX21, $_ANDNOT_, $_ORNOT_, $_MUX_, $_TBUF_.
    let l2_p = [("INIT", s("0x6"))];
    let l2_c = [("A", n(10)), ("B", n(11)), ("Z", n(30))];
    add_pins(&mut m, "u_lut2", "LUT2", &l2_p, &l2_c);
    add_pins(&mut m, "u_inv", "INV", &[], &[("A", n(30)), ("Z", n(31))]);
    add_pins(&mut m, "u_vhi", "VHI", &[], &[("Z", n(32))]);
    add_pins(&mut m, "u_vlo", "VLO", &[], &[("Z", n(33))]);
    let pf_c = [
        ("ALUT", n(30)),
        ("BLUT", n(31)),
        ("C0", n(12)),
        ("Z", n(34)),
    ];
    add_pins(&mut m, "u_pfumx", "PFUMX", &[], &pf_c);
    let l6_c = [("D0", n(34)), ("D1", n(13)), ("SD", n(21)), ("Z", n(35))];
    add_pins(&mut m, "u_l6mux", "L6MUX21", &[], &l6_c);
    let an_c = [("A", n(35)), ("B", n(33)), ("Y", n(36))];
    add_pins(&mut m, "u_andnot", "$_ANDNOT_", &[], &an_c);
    let on_c = [("A", n(36)), ("B", n(32)), ("Y", n(37))];
    add_pins(&mut m, "u_ornot", "$_ORNOT_", &[], &on_c);
    let mx_c = [("A", n(36)), ("B", n(37)), ("S", n(19)), ("Y", n(200))];
    add_pins(&mut m, "u_mux", "$_MUX_", &[], &mx_c);
    let tb_c = [("A", n(10)), ("E", n(18)), ("Y", n(19))];
    add_pins(&mut m, "u_tbuf", "$_TBUF_", &[], &tb_c);

    // CCU2C carry slice feeding FFs across primary clk, PLL CLKOP (falling), and OSCG.
    let ccu_p = [
        ("INIT0", s("0x6008")),
        ("INIT1", s("0x6008")),
        ("INJECT1_0", s("NO")),
        ("INJECT1_1", s("NO")),
    ];
    let ccu_c = [
        ("CIN", n(36)),
        ("A0", n(10)),
        ("B0", n(14)),
        ("C0", o),
        ("D0", o),
        ("A1", n(11)),
        ("B1", n(15)),
        ("C1", o),
        ("D1", o),
        ("S0", n(40)),
        ("S1", n(41)),
        ("COUT", n(201)),
    ];
    add_pins(&mut m, "u_ccu", "CCU2C", &ccu_p, &ccu_c);
    let ff0_p = [
        ("CEMUX", s("CE")),
        ("SRMODE", s("ASYNC")),
        ("LSRMODE", s("PRLD")),
        ("REGSET", s("RESET")),
        ("GSR", s("ENABLED")),
    ];
    let ff0_c = [
        ("CLK", n(2)),
        ("CE", n(4)),
        ("LSR", n(3)),
        ("DI", n(40)),
        ("M", n(12)),
        ("Q", n(202)),
    ];
    add_pins(&mut m, "u_ff_prld", "TRELLIS_FF", &ff0_p, &ff0_c);
    let ff1_p = [
        ("CLKMUX", s("INV")),
        ("CEMUX", s("1 ")),
        ("SRMODE", s("LSR_OVER_CE")),
        ("REGSET", s("SET")),
        ("GSR", s("DISABLED")),
    ];
    let ff1_c = [("CLK", n(20)), ("LSR", n(3)), ("DI", n(41)), ("Q", n(203))];
    add_pins(&mut m, "u_ff_pll_neg", "TRELLIS_FF", &ff1_p, &ff1_c);
    let ff2_p = [("CEMUX", s("1 ")), ("SRMODE", s("ASYNC"))];
    let ff2_c = [("CLK", n(23)), ("LSR", n(3)), ("DI", n(202)), ("Q", n(204))];
    add_pins(&mut m, "u_ff_oscg", "TRELLIS_FF", &ff2_p, &ff2_c);

    // DPR16X4 with fixed RAD=1 while writes hit dynamic WAD=addr.
    let dpr_p = [("INITVAL", s("0x0000000000000050"))];
    let dpr_c = [
        ("WCK", vec![n(2)]),
        ("WRE", vec![n(5)]),
        ("WAD", bus(14, 4)),
        ("DI", bus(10, 4)),
        ("RAD", vec![o, z, z, z]),
        ("DO", vec![n(205), n(206), n(42), n(43)]),
    ];
    add_cell(&mut m, "u_dpr", "TRELLIS_DPR16X4", &dpr_p, &dpr_c);

    // Two DP16KDs sharing one address bus: OutReg ReadBeforeWrite + NoReg WriteThrough.
    for (name, wm, rm, out_bit) in [
        ("u_bram_rbw", "READBEFOREWRITE", "OUTREG", 207u32),
        ("u_bram_wt", "WRITETHROUGH", "NOREG", 208u32),
    ] {
        let bp = [
            ("DATA_WIDTH_A", YosysParam::Uint(9)),
            ("DATA_WIDTH_B", YosysParam::Uint(9)),
            ("WRITEMODE_A", s(wm)),
            ("REGMODE_A", s(rm)),
            ("RESETMODE", s("ASYNC")),
            ("GSR", s("ENABLED")),
            ("INITVAL_00", s("0x155")),
        ];
        let bc = [
            ("CLKA", n(2)),
            ("CLKB", z),
            ("CEA", n(4)),
            ("CEB", z),
            ("OCEA", n(6)),
            ("WEA", n(5)),
            ("RSTA", n(3)),
            ("DIA0", n(10)),
            ("DIA1", n(11)),
            ("DOA0", n(out_bit)),
            ("ADA3", n(14)),
            ("ADA4", n(15)),
            ("ADA5", n(16)),
            ("ADA6", n(17)),
        ];
        add_pins(&mut m, name, "DP16KD", &bp, &bc);
    }

    // Registered MULT18X18D (pipeline + output regs) on clk.
    let mp = [
        ("REG_PIPELINE_CLK", s("CLK0")),
        ("REG_OUTPUT_CLK", s("CLK0")),
    ];
    let mc = [
        ("CLK0", n(2)),
        ("CE0", n(4)),
        ("RST0", n(3)),
        ("A0", n(10)),
        ("A1", n(11)),
        ("B0", n(12)),
        ("B1", n(13)),
        ("P0", n(209)),
    ];
    add_pins(&mut m, "u_mult", "MULT18X18D", &mp, &mc);

    // Two cascaded ring-oscillator loops (loop 0 feeds loop 1 and outputs 210/211).
    for (name, init, a, b, outp) in [
        ("ro0_a", "0x5555", n(62), z, 60u32),
        ("ro0_b", "0x5555", n(60), z, 61),
        ("ro0_c", "0x5555", n(61), z, 62),
        ("ro0_out", "0x5555", n(60), z, 210),
        ("ro1_a", "0x6666", n(64), n(210), 63),
        ("ro1_b", "0x5555", n(63), z, 64),
    ] {
        let lc = [("A", a), ("B", b), ("C", z), ("D", z), ("Z", n(outp))];
        add_pins(&mut m, name, "LUT4", &[("INIT", s(init))], &lc);
    }
    add_pins(
        &mut m,
        "ro1_out",
        "$_BUF_",
        &[],
        &[("A", n(64)), ("Y", n(211))],
    );

    let mut fast = RtlSim::from_module(&m).unwrap();
    let mut reference = RtlSim::from_module(&m).unwrap();
    assert_eq!(fast.comb_loop_cell_count(), 5);
    fast.set_loop_hook(Some(Box::new(CyclePureHook)));
    reference.set_loop_hook(Some(Box::new(CyclePureHook)));

    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    for cyc in 0u64..160 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let addr = if cyc.is_multiple_of(3) {
            1
        } else {
            (rng >> 8) & 0xF
        };
        for sim in [&mut fast, &mut reference] {
            let stim = [
                ("rst", u64::from(cyc < 3 || cyc == 70)),
                ("gsr", u64::from(cyc != 40)),
                ("ce", (rng >> 1) & 1),
                ("we", (rng >> 2) & 1),
                ("oce", (rng >> 3) & 1),
                ("din", (rng >> 4) & 0xF),
                ("addr", addr),
                ("ts_oe", (rng >> 12) & 1),
            ];
            for (p, v) in stim {
                sim.set_input_deferred(p, v).unwrap();
            }
            sim.set_inout_pull("io_pin", 0, ((rng >> 13) & 1) != 0, ((rng >> 14) & 1) != 0)
                .unwrap();
        }
        if cyc.is_multiple_of(20) {
            let snap = reference.snapshot().unwrap();
            reference.restore(&snap).unwrap();
        }
        if !cyc.is_multiple_of(5) && !(cyc + 1).is_multiple_of(5) {
            reference.eval_comb();
        }
        fast.tick_cycle();
        reference.tick_cycle();
        assert_eq!(
            fast.get_output("obs").unwrap(),
            reference.get_output("obs").unwrap()
        );
        assert_eq!(fast.state_digest(), reference.state_digest());
    }
}

#[test]
fn dp16kd_outreg_rbw_and_dual_clock_tick_clocks() {
    let mut m = YosysModule::default();
    for (name, id) in [("clka", 2), ("clkb", 3), ("wea", 4), ("ocea", 5)] {
        add_port(&mut m, name, YosysPortDir::Input, vec![n(id)]);
    }
    add_port(&mut m, "dia", YosysPortDir::Input, bus(10, 9));
    add_port(&mut m, "doa", YosysPortDir::Output, bus(20, 9));
    add_port(&mut m, "dob", YosysPortDir::Output, bus(30, 9));
    let mut conns = vec![
        ("CLKA".to_string(), n(2)),
        ("CLKB".to_string(), n(3)),
        ("CEA".to_string(), YosysBit::One),
        ("CEB".to_string(), YosysBit::One),
        ("OCEA".to_string(), n(5)),
        ("OCEB".to_string(), YosysBit::One),
        ("WEA".to_string(), n(4)),
    ];
    for i in 0..9u32 {
        conns.push((format!("DIA{i}"), n(10 + i)));
        conns.push((format!("DOA{i}"), n(20 + i)));
        conns.push((format!("DOB{i}"), n(30 + i)));
    }
    let refs: Vec<(&str, YosysBit)> = conns.iter().map(|(k, b)| (k.as_str(), *b)).collect();
    let params = [
        ("DATA_WIDTH_A", YosysParam::Uint(9)),
        ("DATA_WIDTH_B", YosysParam::Uint(9)),
        ("WRITEMODE_A", s("READBEFOREWRITE")),
        ("REGMODE_A", s("OUTREG")),
        ("REGMODE_B", s("NOREG")),
        ("INITVAL_00", s("0x000A5")),
    ];
    add_pins(&mut m, "ram", "DP16KD", &params, &refs);

    let mut sim = RtlSim::from_module(&m).unwrap();
    let step = |sim: &mut RtlSim, pairs: &[(&str, u64)]| {
        for &(p, v) in pairs {
            sim.set_input_deferred(p, v).unwrap();
        }
        sim.tick_clocks();
    };
    let s0 = [
        ("wea", 1),
        ("ocea", 0),
        ("dia", 0x13C),
        ("clka", 1),
        ("clkb", 1),
    ];
    step(&mut sim, &s0);
    assert_eq!(sim.get_output("dob").unwrap(), 0x0A5);
    assert_eq!(sim.get_output("doa").unwrap(), 0);
    step(&mut sim, &[("clka", 0), ("clkb", 0)]);
    step(&mut sim, &[("ocea", 1), ("clka", 1), ("clkb", 1)]);
    assert_eq!(sim.get_output("dob").unwrap(), 0x13C);
    assert_eq!(sim.get_output("doa").unwrap(), 0x0A5);
    step(&mut sim, &[("clka", 0)]);
    step(&mut sim, &[("clka", 1)]);
    assert_eq!(sim.get_output("doa").unwrap(), 0x13C);
}

#[test]
fn optional_external_ecp5_smoke() {
    if let Ok(bit_path) = std::env::var("GNDLI_TEST_ECP5_BIT") {
        let bytes = std::fs::read(&bit_path).expect("read external bitstream");
        let parsed = Ecp5Bitstream::parse(&bytes).expect("parse external bitstream");
        assert!(parsed.done_seen && parsed.crc_checks_passed > 0);
        println!(
            "BIT_SMOKE device={:?} id={:#010x} frames={} frame_bytes={} ebr={} crc_ok={}",
            parsed.device,
            parsed.device.map_or(0, Ecp5DeviceId::idcode),
            parsed.frame_count,
            parsed.frame_bytes,
            parsed.ebr_inits.len(),
            parsed.crc_checks_passed
        );
    }
    if let Ok(json_path) = std::env::var("GNDLI_TEST_ECP5_JSON") {
        let t0 = std::time::Instant::now();
        let bytes = std::fs::read(&json_path).expect("read external yosys json");
        let nl = YosysNetlist::from_json_slice(&bytes).expect("parse external yosys json");
        let t_parse = t0.elapsed();
        let t1 = std::time::Instant::now();
        let mut sim = RtlSim::from_netlist(&nl).expect("compile external rtl sim");
        let t_compile = t1.elapsed();
        let st = sim.stats();
        let iters = 200u64;
        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            sim.tick_cycle();
        }
        let cps = (iters as f64) / t2.elapsed().as_secs_f64().max(1e-9);
        println!(
            "RTL_SMOKE parse_ms={:.1} compile_ms={:.1} cells={} comb={} loops={} dffs={} brams={} dprams={} mults={} wires={} clks={} cps={:.1}",
            t_parse.as_secs_f64() * 1000.0,
            t_compile.as_secs_f64() * 1000.0,
            st.cell_count,
            st.comb_op_count,
            st.loop_op_count,
            st.dff_count,
            st.bram_count,
            st.dpram_count,
            st.mult_count,
            st.wire_count,
            st.clock_domain_count,
            cps
        );
    }
}
