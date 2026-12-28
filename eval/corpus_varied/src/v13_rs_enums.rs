// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: rust_enums */
use std::hint::black_box;

#[derive(Clone, Copy)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Copy)]
enum EvalErr {
    DivZero,
    Overflow,
    UnknownVar,
}

impl EvalErr {
    fn code(self) -> i32 {
        match self {
            EvalErr::DivZero => 1,
            EvalErr::Overflow => 2,
            EvalErr::UnknownVar => 3,
        }
    }
}

enum Expr {
    Lit(i64),
    Var(usize),
    UnaryNeg(Box<Expr>),
    Binary(Op, Box<Expr>, Box<Expr>),
}

struct Env {
    slots: [Option<i64>; 4],
}

impl Env {
    fn new(values: [Option<i64>; 4]) -> Self {
        Self { slots: values }
    }

    fn get(&self, idx: usize) -> Result<i64, EvalErr> {
        match self.slots.get(idx).copied().flatten() {
            Some(v) => Ok(v),
            None => Err(EvalErr::UnknownVar),
        }
    }
}

impl Expr {
    #[inline(never)]
    fn eval(&self, env: &Env) -> Result<i64, EvalErr> {
        match self {
            Expr::Lit(v) => Ok(*v),
            Expr::Var(idx) => env.get(*idx),
            Expr::UnaryNeg(inner) => inner.eval(env)?.checked_neg().ok_or(EvalErr::Overflow),
            Expr::Binary(op, lhs, rhs) => {
                let a = lhs.eval(env)?;
                let b = rhs.eval(env)?;
                match op {
                    Op::Add => a.checked_add(b).ok_or(EvalErr::Overflow),
                    Op::Sub => a.checked_sub(b).ok_or(EvalErr::Overflow),
                    Op::Mul => a.checked_mul(b).ok_or(EvalErr::Overflow),
                    Op::Div => {
                        if b == 0 {
                            Err(EvalErr::DivZero)
                        } else {
                            a.checked_div(b).ok_or(EvalErr::Overflow)
                        }
                    }
                }
            }
        }
    }
}

fn main() {
    let env = Env::new([Some(black_box(12)), Some(black_box(5)), None, Some(black_box(0))]);
    let exprs = [
        Expr::Binary(
            Op::Add,
            Box::new(Expr::Binary(Op::Mul, Box::new(Expr::Var(0)), Box::new(Expr::Lit(4)))),
            Box::new(Expr::UnaryNeg(Box::new(Expr::Var(1)))),
        ),
        Expr::Binary(Op::Div, Box::new(Expr::Var(0)), Box::new(Expr::Var(3))),
        Expr::Binary(Op::Sub, Box::new(Expr::Var(2)), Box::new(Expr::Lit(1))),
        Expr::Binary(Op::Add, Box::new(Expr::Lit(i64::MAX)), Box::new(Expr::Lit(1))),
    ];
    let mut acc: i64 = 0;
    let mut err_mask: i32 = 0;
    for (i, expr) in exprs.iter().enumerate() {
        match expr.eval(&env) {
            Ok(v) => acc = acc.wrapping_mul(31).wrapping_add(v),
            Err(err) => err_mask |= err.code() << (i * 4),
        }
    }
    println!("v13_rs_enums:acc={acc}:err={err_mask:x}");
}
