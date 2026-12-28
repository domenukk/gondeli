// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: cpp_vtable */
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

class Shape {
public:
    virtual ~Shape() = default;
    virtual int64_t area_scaled() const = 0;
    virtual int64_t perimeter_scaled() const = 0;
    virtual uint32_t kind_id() const = 0;
};

class Rect final : public Shape {
    int64_t w_;
    int64_t h_;
public:
    Rect(int64_t w, int64_t h) : w_(w), h_(h) {}
    NOINLINE int64_t area_scaled() const override { return w_ * h_ * 100; }
    NOINLINE int64_t perimeter_scaled() const override { return 2 * (w_ + h_) * 100; }
    uint32_t kind_id() const override { return 1; }
};

class Circle final : public Shape {
    int64_t r_;
public:
    explicit Circle(int64_t r) : r_(r) {}
    NOINLINE int64_t area_scaled() const override { return r_ * r_ * 314; }
    NOINLINE int64_t perimeter_scaled() const override { return 2 * r_ * 314; }
    uint32_t kind_id() const override { return 2; }
};

class RightTriangle final : public Shape {
    int64_t a_;
    int64_t b_;
    int64_t c_;
public:
    RightTriangle(int64_t a, int64_t b, int64_t c) : a_(a), b_(b), c_(c) {}
    NOINLINE int64_t area_scaled() const override { return (a_ * b_) * 50; }
    NOINLINE int64_t perimeter_scaled() const override { return (a_ + b_ + c_) * 100; }
    uint32_t kind_id() const override { return 3; }
};

class Node {
public:
    virtual ~Node() = default;
    virtual int64_t eval(int64_t x) const = 0;
};

class LitNode final : public Node {
    int64_t val_;
public:
    explicit LitNode(int64_t v) : val_(v) {}
    NOINLINE int64_t eval(int64_t) const override { return val_; }
};

class VarNode final : public Node {
public:
    NOINLINE int64_t eval(int64_t x) const override { return x; }
};

class BinNode final : public Node {
    char op_;
    std::unique_ptr<Node> lhs_;
    std::unique_ptr<Node> rhs_;
public:
    BinNode(char op, std::unique_ptr<Node> l, std::unique_ptr<Node> r)
        : op_(op), lhs_(std::move(l)), rhs_(std::move(r)) {}
    NOINLINE int64_t eval(int64_t x) const override {
        int64_t a = lhs_->eval(x);
        int64_t b = rhs_->eval(x);
        switch (op_) {
            case '+': return a + b;
            case '-': return a - b;
            case '*': return a * b;
            default: return a ^ b;
        }
    }
};

NOINLINE int64_t sum_shapes(const std::vector<std::unique_ptr<Shape>> &shapes) {
    int64_t total = 0;
    for (const auto &s : shapes) {
        total += s->area_scaled() * static_cast<int64_t>(s->kind_id()) + s->perimeter_scaled();
    }
    return total;
}

int main() {
    std::vector<std::unique_ptr<Shape>> shapes;
    shapes.push_back(std::make_unique<Rect>(7, 11));
    shapes.push_back(std::make_unique<Circle>(5));
    shapes.push_back(std::make_unique<RightTriangle>(3, 4, 5));
    shapes.push_back(std::make_unique<Rect>(2, 19));
    int64_t stotal = sum_shapes(shapes);

    /* (x * 3 + 5) ^ (x - 2) */
    auto expr = std::make_unique<BinNode>(
        '^',
        std::make_unique<BinNode>(
            '+',
            std::make_unique<BinNode>('*', std::make_unique<VarNode>(), std::make_unique<LitNode>(3)),
            std::make_unique<LitNode>(5)),
        std::make_unique<BinNode>('-', std::make_unique<VarNode>(), std::make_unique<LitNode>(2)));
    int64_t etotal = 0;
    for (int64_t x = 0; x < 16; x++) {
        etotal = etotal * 13 + expr->eval(x);
    }
    std::printf("v11_cpp_vtable:shapes=%lld:expr=%lld\n",
                static_cast<long long>(stotal), static_cast<long long>(etotal));
    return 0;
}
