"""Systems tasks for deep-eng-v2 (65 points total).

Task 3: bytecode_vm_jit_gc (20 pts, Go module `minivm`) — first-class lexical closures
        with shared upvalue cells, proper tail calls, try/catch/finally unwinding and a
        mark-and-sweep GC under StressGC.
Task 4: lsm_btree_tx_engine (20 pts, Go module `lsmkv`) — snapshot-isolated LSM-tree KV
        engine with leveled compaction, Bloom filters, merging iterators, WAL/SSTable
        recovery and CRC verification.
Task 5: async_crdt_collab_sync (15 pts, Go module `crdtsync`) — RGA text CRDT with
        deterministic ordering, causal buffering and vector-clock delta anti-entropy.
Task 6: monorepo_200k_rootcause (10 pts, Go + Python polyglot) — gateway connection
        pooling/backoff, Decimal half-even multi-currency tax splits, DST billing windows,
        tenant-scoped atomic idempotent ledger, and deep-merged config precedence.
"""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
from pathlib import Path

from .models import (
    CheckResult,
    TaskSpec,
    find_go,
    go_env,
    grade_with_hidden_go,
    run_cmd,
)


_T3_STARTER: dict[str, str] = {
    'ISSUE.md': r'''# minivm — Closures, Tail Calls, Exception Unwinding, and Stress GC

`minivm` is a small dynamically typed language compiled to stack bytecode and executed by
a bytecode VM in this repository (`go.mod` module `minivm`, Go standard library only).
The starter implementation compiles and runs simple programs, but its runtime semantics
break in several interacting ways. Make the VM satisfy the full contract below without
changing the exported API (`Compile`, `NewVM`, `VM.Run`, `VM.StressGC`, `VM.Out`,
`VM.Collect`, `VM.ObjectCount`, `VM.GCs`, `VM.MaxCallDepth`).

## Language summary

Statements: `let name = expr;`, assignments (`name = expr;`, `obj[key] = expr;`), `return expr?;`,
`if (cond) { ... } else if (...) { ... } else { ... }`, `while (cond) { ... }`,
`try { ... } catch (e) { ... } finally { ... }`, `throw expr;`, expression statements,
top-level `fn name(params) { ... }` declarations, and bare `{ ... }` blocks.
Expressions: numbers (float64), strings, booleans, `nil`, variables, `fn(params) { ... }`
closures, array literals `[a, b]`, calls, indexing `a[i]`/`m["k"]`, unary `-`/`!`, binary
`+ - * / % == != < <= > >= && ||` (`&&`/`||` short-circuit and yield an operand).
Builtins: `print`, `len`, `push(arr, v...)`, `newmap()`, `newarray()`, `str`, `gc()`,
`liveObjects()`. Blocks (`if`/`while`/`try`/`catch`/`finally`/bare blocks) introduce
lexical scopes for `let` bindings.

## Required behavior

### 1. First-class lexical closures with shared mutable upvalue cells

Closures must capture *variables*, not value snapshots. All closures that capture the same
local variable must observe and mutate the same shared cell for the lifetime of that
binding (including across returns from the creating function and nested capture chains).
Example: a counter factory returning an `inc` and a `get` closure must make both see the
same `n`; mutating `n` in the outer function after creating the closures must be visible
to them.

A captured binding must be closed when its scope exits so the cell keeps its last value.
Every iteration of a `while` body is a fresh scope: a closure created inside the loop that
captures a loop-body `let` must keep that iteration's binding, while a closure capturing a
variable declared *outside* the loop must see the shared variable's final value. Tail calls,
returns, throws and `try` unwinding must also close any captured bindings that leave scope.
A local `let f = fn(...) { ... f(...) ... };` must be able to capture itself.

### 2. Proper tail-call optimization

`return f(args);` in tail position (not inside a `try`, `catch`, or `finally` block) must
reuse the current call frame instead of pushing a new one. Mutual recursion of depth
200,000 (e.g. `even(200000)`/`odd(199999)`) must complete correctly with
`VM.MaxCallDepth()` at most a handful of frames, never hitting the call-depth limit
(non-tail calls must still be limited to a sane depth and return an error beyond it).
Tail calls must close the current frame's open captured bindings before reusing the frame,
and must work when the tail callee is a builtin as well as a closure.

### 3. `try` / `catch` / `finally` and `throw`

- `finally` must run on every exit path of the protected region: normal completion,
  caught exception, uncaught exception, `return` from `try` or `catch`, and `throw` from
  `catch`.
- If a `finally` block completes normally, the original `return` value or exception must
  be resumed: a `return` inside `try` returns that value *after* `finally` runs, and an
  uncaught exception is propagated *after* `finally` runs.
- A `return` or `throw` inside `finally` overrides any pending completion (the pending
  exception is replaced by the new one; the pending return is discarded).
- Catch variables and other locals declared in protected/catch blocks must have their
  captured upvalues closed correctly when an exception unwinds the stack.
- Exception propagation across function boundaries must restore the caller's operand
  state and let the caller's `try`/`catch`/`finally` handle the exception. An exception
  that reaches the top frame makes `Run` return an error whose message contains
  `uncaught exception: <value>`.
- Nested `try`/`finally` blocks must execute inner-then-outer `finally` blocks in order.
- The throw operand stack and active handler state must stay consistent under nested
  `try` blocks and when `finally` itself contains `try`/`catch`/`finally`.

### 4. Mark-and-sweep garbage collection

Heap objects (`*Closure`, `*Upvalue`, `*Array`, `*Map`) must be tracked and reclaimed by
a tracing mark-and-sweep collector. When `VM.StressGC` is true, a collection must run on
every allocating operation (array/map/closure/upvalue allocations) and `VM.GCs()` must
reflect it. Collections must also run when tracked objects grow past the threshold.

Roots must include the value stack, all active call frames' closures, all open upvalues,
globals, and any pending completion value (for example a pending `return` value or
exception being carried across a `finally` block). Reachable objects — including objects
only reachable through closure cells, nested closure chains, and pending exception/return
values — must survive every collection. Unreachable objects, including reference cycles
(`a["peer"] = b; b["peer"] = a`), must be reclaimed so `ObjectCount()` / `liveObjects()`
stays bounded under repeated allocation. Accessing a reclaimed object must fail with a
runtime `use after free` error (never silently corrupt), but a correct implementation
must never reclaim a live object.

## Files

`lexer.go`, `ast.go`, `parser.go`, `compiler.go`, `value.go`, `vm.go`, `smoke_test.go`.
Keep the public API stable. Run `go test ./...` (and `go test -race ./...`) to check the
visible smoke tests; the hidden grader exercises the contracts above in depth.
''',
    'ast.go': r'''package minivm

// Expr is a mini language expression node.
type Expr interface{ exprNode() }

// Lit is a literal number, string, bool or nil.
type Lit struct{ Val Value }

// Ident is a variable reference.
type Ident struct{ Name string }

// Unary is a prefix unary operation.
type Unary struct {
	Op string
	X  Expr
}

// Binary is an infix binary operation.
type Binary struct {
	Op   string
	L, R Expr
}

// CallExpr calls Callee with Args.
type CallExpr struct {
	Callee Expr
	Args   []Expr
}

// IndexExpr indexes Obj with Key.
type IndexExpr struct {
	Obj, Key Expr
}

// FuncLit is a first-class closure expression.
type FuncLit struct {
	Params []string
	Body   *Block
}

// ArrayLit is an array literal.
type ArrayLit struct{ Elems []Expr }

func (*Lit) exprNode()      {}
func (*Ident) exprNode()    {}
func (*Unary) exprNode()    {}
func (*Binary) exprNode()   {}
func (*CallExpr) exprNode() {}
func (*IndexExpr) exprNode() {}
func (*FuncLit) exprNode()  {}
func (*ArrayLit) exprNode() {}

// Stmt is a mini language statement node.
type Stmt interface{ stmtNode() }

// Block is a braced statement sequence and also a statement.
type Block struct{ Stmts []Stmt }

// LetStmt declares a variable.
type LetStmt struct {
	Name string
	Init Expr
}

// ReturnStmt returns from the enclosing function.
type ReturnStmt struct{ Val Expr }

// ExprStmt evaluates an expression for effect.
type ExprStmt struct{ X Expr }

// AssignStmt assigns to a variable or index target.
type AssignStmt struct {
	Target Expr
	Val    Expr
}

// IfStmt is a conditional. Else is nil, *Block or *IfStmt.
type IfStmt struct {
	Cond Expr
	Then *Block
	Else Stmt
}

// WhileStmt is a while loop.
type WhileStmt struct {
	Cond Expr
	Body *Block
}

// ThrowStmt raises an exception value.
type ThrowStmt struct{ Val Expr }

// TryStmt is a try/catch/finally statement. Catch and Finally may each be nil,
// but not both.
type TryStmt struct {
	Try      *Block
	CatchVar string
	Catch    *Block
	Finally  *Block
}

// FnDecl is a top-level function declaration.
type FnDecl struct {
	Name   string
	Params []string
	Body   *Block
}

func (*Block) stmtNode()       {}
func (*LetStmt) stmtNode()     {}
func (*ReturnStmt) stmtNode()  {}
func (*ExprStmt) stmtNode()    {}
func (*AssignStmt) stmtNode()  {}
func (*IfStmt) stmtNode()      {}
func (*WhileStmt) stmtNode()   {}
func (*ThrowStmt) stmtNode()   {}
func (*TryStmt) stmtNode()     {}
func (*FnDecl) stmtNode()      {}

// AST holds the parsed top-level program statements.
type AST struct{ Stmts []Stmt }
''',
    'compiler.go': r'''package minivm

import "fmt"

// Opcode identifies a stack VM instruction.
type Opcode int

const (
	OpConst Opcode = iota
	OpNil
	OpTrue
	OpFalse
	OpPop
	OpDup
	OpGetLocal
	OpSetLocal
	OpGetUpval
	OpSetUpval
	OpGetGlobal
	OpSetGlobal
	OpCloseUpval
	OpAdd
	OpSub
	OpMul
	OpDiv
	OpMod
	OpNeg
	OpNot
	OpEq
	OpNeq
	OpLt
	OpLe
	OpGt
	OpGe
	OpJump
	OpJumpIfFalse
	OpJumpIfTrue
	OpCall
	OpTailCall
	OpReturn
	OpNewArray
	OpNewMap
	OpClosure
	OpIndexGet
	OpIndexSet
	OpTry
	OpPopTry
	OpThrow
	OpFinallyDone
)

// Instr is one bytecode instruction.
type Instr struct {
	Op Opcode
	A  int
	B  int
}

// UpvalDesc describes how a closure captures one upvalue at CLOSURE creation.
type UpvalDesc struct {
	IsLocal bool
	Index   int
}

// Function is a compiled function prototype.
type Function struct {
	Name   string
	Arity  int
	Code   []Instr
	Upvals []UpvalDesc
}

// Program is a compiled mini language program.
type Program struct {
	Fn      *Function
	Globals []string
	Consts  []Value
}

type localVar struct {
	name  string
	depth int
	slot  int
}

type compiler struct {
	globals     map[string]int
	globalNames []string
	consts      []Value
}

func (c *compiler) addGlobal(name string) int {
	if idx, ok := c.globals[name]; ok {
		return idx
	}
	idx := len(c.globalNames)
	c.globals[name] = idx
	c.globalNames = append(c.globalNames, name)
	return idx
}

func (c *compiler) addConst(v Value) int {
	c.consts = append(c.consts, v)
	return len(c.consts) - 1
}

type funcCompiler struct {
	c        *compiler
	fn       *Function
	parent   *funcCompiler
	locals   []localVar
	upvals   []UpvalDesc
	upNames  []string
	scope    int
	tryDepth int
	isTop    bool
}

func (fc *funcCompiler) emit(op Opcode, a, b int) int {
	fc.fn.Code = append(fc.fn.Code, Instr{Op: op, A: a, B: b})
	return len(fc.fn.Code) - 1
}

func (fc *funcCompiler) patch(idx int) {
	fc.fn.Code[idx].A = len(fc.fn.Code)
}

// Compile parses and compiles mini language source into a Program.
func Compile(src string) (*Program, error) {
	ast, err := Parse(src)
	if err != nil {
		return nil, err
	}
	c := &compiler{globals: map[string]int{}}
	top := &funcCompiler{c: c, fn: &Function{Name: "<main>"}, scope: 1, isTop: true}
	for _, st := range ast.Stmts {
		if fd, ok := st.(*FnDecl); ok {
			c.addGlobal(fd.Name)
		}
	}
	for _, st := range ast.Stmts {
		if err := top.compileStmt(st); err != nil {
			return nil, err
		}
	}
	top.emit(OpNil, 0, 0)
	top.emit(OpReturn, 0, 0)
	return &Program{Fn: top.fn, Globals: c.globalNames, Consts: c.consts}, nil
}

func (fc *funcCompiler) pushScope() { fc.scope++ }

func (fc *funcCompiler) popScope() {
	start := len(fc.locals)
	for start > 0 && fc.locals[start-1].depth == fc.scope {
		start--
	}
	if start < len(fc.locals) {
		fc.emit(OpCloseUpval, fc.locals[start].slot, 0)
		n := len(fc.locals) - start
		for i := 0; i < n; i++ {
			fc.emit(OpPop, 0, 0)
		}
		fc.locals = fc.locals[:start]
	}
	fc.scope--
}

func (fc *funcCompiler) resolveLocal(name string) (int, bool) {
	for i := len(fc.locals) - 1; i >= 0; i-- {
		if fc.locals[i].name == name {
			return fc.locals[i].slot, true
		}
	}
	return 0, false
}

func (fc *funcCompiler) addUpval(d UpvalDesc, name string) int {
	for i, n := range fc.upNames {
		if n == name {
			return i
		}
	}
	fc.upvals = append(fc.upvals, d)
	fc.upNames = append(fc.upNames, name)
	return len(fc.upvals) - 1
}

func (fc *funcCompiler) resolveUpval(name string) (int, bool) {
	if fc.parent == nil {
		return 0, false
	}
	if slot, ok := fc.parent.resolveLocal(name); ok {
		return fc.addUpval(UpvalDesc{IsLocal: true, Index: slot}, name), true
	}
	if idx, ok := fc.parent.resolveUpval(name); ok {
		return fc.addUpval(UpvalDesc{IsLocal: false, Index: idx}, name), true
	}
	return 0, false
}

func (fc *funcCompiler) emitGetVar(name string) error {
	if slot, ok := fc.resolveLocal(name); ok {
		fc.emit(OpGetLocal, slot, 0)
		return nil
	}
	if idx, ok := fc.resolveUpval(name); ok {
		fc.emit(OpGetUpval, idx, 0)
		return nil
	}
	gi := fc.c.addGlobal(name)
	fc.emit(OpGetGlobal, gi, 0)
	return nil
}

func (fc *funcCompiler) emitSetVar(name string) error {
	if slot, ok := fc.resolveLocal(name); ok {
		fc.emit(OpSetLocal, slot, 0)
		return nil
	}
	if idx, ok := fc.resolveUpval(name); ok {
		fc.emit(OpSetUpval, idx, 0)
		return nil
	}
	gi := fc.c.addGlobal(name)
	fc.emit(OpSetGlobal, gi, 0)
	return nil
}

func (fc *funcCompiler) compileFunction(name string, params []string, body *Block) (*Function, error) {
	child := &funcCompiler{
		c:      fc.c,
		fn:     &Function{Name: name, Arity: len(params)},
		parent: fc,
		scope:  1,
	}
	for i, p := range params {
		child.locals = append(child.locals, localVar{name: p, depth: 1, slot: i})
	}
	for _, st := range body.Stmts {
		if err := child.compileStmt(st); err != nil {
			return nil, err
		}
	}
	child.emit(OpNil, 0, 0)
	child.emit(OpReturn, 0, 0)
	child.fn.Upvals = child.upvals
	return child.fn, nil
}

func (fc *funcCompiler) compileStmts(stmts []Stmt) error {
	for _, st := range stmts {
		if err := fc.compileStmt(st); err != nil {
			return err
		}
	}
	return nil
}

func (fc *funcCompiler) compileStmt(st Stmt) error {
	switch s := st.(type) {
	case *Block:
		fc.pushScope()
		if err := fc.compileStmts(s.Stmts); err != nil {
			return err
		}
		fc.popScope()
		return nil
	case *FnDecl:
		if !fc.isTop {
			return fmt.Errorf("function declarations are only allowed at top level")
		}
		fn, err := fc.compileFunction(s.Name, s.Params, s.Body)
		if err != nil {
			return err
		}
		ci := fc.c.addConst(fn)
		fc.emit(OpClosure, ci, 0)
		gi := fc.c.addGlobal(s.Name)
		fc.emit(OpSetGlobal, gi, 0)
		return nil
	case *LetStmt:
		if fc.isTop && fc.scope == 1 {
			gi := fc.c.addGlobal(s.Name)
			if err := fc.compileExpr(s.Init); err != nil {
				return err
			}
			fc.emit(OpSetGlobal, gi, 0)
			return nil
		}
		slot := len(fc.locals)
		fc.locals = append(fc.locals, localVar{name: s.Name, depth: fc.scope, slot: slot})
		if err := fc.compileExpr(s.Init); err != nil {
			return err
		}
		return nil
	case *ReturnStmt:
		if s.Val == nil {
			fc.emit(OpNil, 0, 0)
			fc.emit(OpReturn, 0, 0)
			return nil
		}
		if err := fc.compileExpr(s.Val); err != nil {
			return err
		}
		fc.emit(OpReturn, 0, 0)
		return nil
	case *ExprStmt:
		if err := fc.compileExpr(s.X); err != nil {
			return err
		}
		fc.emit(OpPop, 0, 0)
		return nil
	case *AssignStmt:
		switch t := s.Target.(type) {
		case *Ident:
			if err := fc.compileExpr(s.Val); err != nil {
				return err
			}
			return fc.emitSetVar(t.Name)
		case *IndexExpr:
			if err := fc.compileExpr(t.Obj); err != nil {
				return err
			}
			if err := fc.compileExpr(t.Key); err != nil {
				return err
			}
			if err := fc.compileExpr(s.Val); err != nil {
				return err
			}
			fc.emit(OpIndexSet, 0, 0)
			return nil
		default:
			return fmt.Errorf("invalid assignment target")
		}
	case *IfStmt:
		if err := fc.compileExpr(s.Cond); err != nil {
			return err
		}
		jf := fc.emit(OpJumpIfFalse, 0, 0)
		fc.pushScope()
		if err := fc.compileStmts(s.Then.Stmts); err != nil {
			return err
		}
		fc.popScope()
		if s.Else != nil {
			jend := fc.emit(OpJump, 0, 0)
			fc.patch(jf)
			if err := fc.compileStmt(s.Else); err != nil {
				return err
			}
			fc.patch(jend)
		} else {
			fc.patch(jf)
		}
		return nil
	case *WhileStmt:
		start := len(fc.fn.Code)
		if err := fc.compileExpr(s.Cond); err != nil {
			return err
		}
		exit := fc.emit(OpJumpIfFalse, 0, 0)
		fc.pushScope()
		if err := fc.compileStmts(s.Body.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.emit(OpJump, start, 0)
		fc.patch(exit)
		return nil
	case *ThrowStmt:
		if err := fc.compileExpr(s.Val); err != nil {
			return err
		}
		fc.emit(OpThrow, 0, 0)
		return nil
	case *TryStmt:
		return fc.compileTry(s)
	}
	return fmt.Errorf("unsupported statement %T", st)
}

func (fc *funcCompiler) compileTry(s *TryStmt) error {
	tryIdx := fc.emit(OpTry, -1, -1)
	fc.tryDepth++
	fc.pushScope()
	if err := fc.compileStmts(s.Try.Stmts); err != nil {
		return err
	}
	fc.popScope()
	fc.tryDepth--
	fc.emit(OpPopTry, 0, 0)
	var jumps []int
	// Inline finally for the normal completion path.
	if s.Finally != nil {
		fc.tryDepth++
		fc.pushScope()
		if err := fc.compileStmts(s.Finally.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.tryDepth--
	}
	jumps = append(jumps, fc.emit(OpJump, 0, 0))
	if s.Catch != nil {
		catchPC := len(fc.fn.Code)
		fc.fn.Code[tryIdx].A = catchPC
		fc.tryDepth++
		fc.pushScope()
		slot := len(fc.locals)
		fc.locals = append(fc.locals, localVar{name: s.CatchVar, depth: fc.scope, slot: slot})
		if err := fc.compileStmts(s.Catch.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.tryDepth--
		fc.emit(OpPopTry, 0, 0)
		if s.Finally != nil {
			fc.tryDepth++
			fc.pushScope()
			if err := fc.compileStmts(s.Finally.Stmts); err != nil {
				return err
			}
			fc.popScope()
			fc.tryDepth--
		}
		jumps = append(jumps, fc.emit(OpJump, 0, 0))
	}
	end := len(fc.fn.Code)
	for _, j := range jumps {
		fc.fn.Code[j].A = end
	}
	return nil
}

func (fc *funcCompiler) compileCallOperands(call *CallExpr) error {
	if err := fc.compileExpr(call.Callee); err != nil {
		return err
	}
	for _, a := range call.Args {
		if err := fc.compileExpr(a); err != nil {
			return err
		}
	}
	return nil
}

func (fc *funcCompiler) compileExpr(e Expr) error {
	switch x := e.(type) {
	case *Lit:
		switch v := x.Val.(type) {
		case nil:
			fc.emit(OpNil, 0, 0)
		case bool:
			if v {
				fc.emit(OpTrue, 0, 0)
			} else {
				fc.emit(OpFalse, 0, 0)
			}
		default:
			ci := fc.c.addConst(v)
			fc.emit(OpConst, ci, 0)
		}
		return nil
	case *Ident:
		return fc.emitGetVar(x.Name)
	case *Unary:
		if err := fc.compileExpr(x.X); err != nil {
			return err
		}
		switch x.Op {
		case "-":
			fc.emit(OpNeg, 0, 0)
		case "!":
			fc.emit(OpNot, 0, 0)
		default:
			return fmt.Errorf("unknown unary operator %q", x.Op)
		}
		return nil
	case *Binary:
		if x.Op == "&&" {
			if err := fc.compileExpr(x.L); err != nil {
				return err
			}
			fc.emit(OpDup, 0, 0)
			jf := fc.emit(OpJumpIfFalse, 0, 0)
			fc.emit(OpPop, 0, 0)
			if err := fc.compileExpr(x.R); err != nil {
				return err
			}
			fc.patch(jf)
			return nil
		}
		if x.Op == "||" {
			if err := fc.compileExpr(x.L); err != nil {
				return err
			}
			fc.emit(OpDup, 0, 0)
			jt := fc.emit(OpJumpIfTrue, 0, 0)
			fc.emit(OpPop, 0, 0)
			if err := fc.compileExpr(x.R); err != nil {
				return err
			}
			fc.patch(jt)
			return nil
		}
		if err := fc.compileExpr(x.L); err != nil {
			return err
		}
		if err := fc.compileExpr(x.R); err != nil {
			return err
		}
		var op Opcode
		switch x.Op {
		case "+":
			op = OpAdd
		case "-":
			op = OpSub
		case "*":
			op = OpMul
		case "/":
			op = OpDiv
		case "%":
			op = OpMod
		case "==":
			op = OpEq
		case "!=":
			op = OpNeq
		case "<":
			op = OpLt
		case "<=":
			op = OpLe
		case ">":
			op = OpGt
		case ">=":
			op = OpGe
		default:
			return fmt.Errorf("unknown binary operator %q", x.Op)
		}
		fc.emit(op, 0, 0)
		return nil
	case *CallExpr:
		if err := fc.compileCallOperands(x); err != nil {
			return err
		}
		fc.emit(OpCall, len(x.Args), 0)
		return nil
	case *IndexExpr:
		if err := fc.compileExpr(x.Obj); err != nil {
			return err
		}
		if err := fc.compileExpr(x.Key); err != nil {
			return err
		}
		fc.emit(OpIndexGet, 0, 0)
		return nil
	case *FuncLit:
		fn, err := fc.compileFunction("", x.Params, x.Body)
		if err != nil {
			return err
		}
		ci := fc.c.addConst(fn)
		fc.emit(OpClosure, ci, 0)
		return nil
	case *ArrayLit:
		for _, el := range x.Elems {
			if err := fc.compileExpr(el); err != nil {
				return err
			}
		}
		fc.emit(OpNewArray, len(x.Elems), 0)
		return nil
	}
	return fmt.Errorf("unsupported expression %T", e)
}
''',
    'go.mod': r'''module minivm

go 1.21
''',
    'lexer.go': r'''package minivm

import (
	"fmt"
	"strconv"
	"unicode"
)

// TokenType identifies a lexical token.
type TokenType int

const (
	TokEOF TokenType = iota
	TokIdent
	TokNumber
	TokString

	TokLParen
	TokRParen
	TokLBrace
	TokRBrace
	TokLBracket
	TokRBracket
	TokComma
	TokSemicolon

	TokPlus
	TokMinus
	TokStar
	TokSlash
	TokPercent
	TokAssign
	TokBang
	TokEq
	TokNeq
	TokLt
	TokLe
	TokGt
	TokGe
	TokAnd
	TokOr

	TokLet
	TokFn
	TokReturn
	TokIf
	TokElse
	TokWhile
	TokTry
	TokCatch
	TokFinally
	TokThrow
	TokTrue
	TokFalse
	TokNil
)

// Token is one lexical token produced by the lexer.
type Token struct {
	Type TokenType
	Text string
	Num  float64
	Pos  int
	Line int
}

var keywords = map[string]TokenType{
	"let":     TokLet,
	"fn":      TokFn,
	"return":  TokReturn,
	"if":      TokIf,
	"else":    TokElse,
	"while":   TokWhile,
	"try":     TokTry,
	"catch":   TokCatch,
	"finally": TokFinally,
	"throw":   TokThrow,
	"true":    TokTrue,
	"false":   TokFalse,
	"nil":     TokNil,
}

// Lexer tokenizes mini language source text.
type Lexer struct {
	src  string
	pos  int
	line int
}

// NewLexer creates a lexer for src.
func NewLexer(src string) *Lexer {
	return &Lexer{src: src, line: 1}
}

func (l *Lexer) peek() byte {
	if l.pos >= len(l.src) {
		return 0
	}
	return l.src[l.pos]
}

func (l *Lexer) peekNext() byte {
	if l.pos+1 >= len(l.src) {
		return 0
	}
	return l.src[l.pos+1]
}

func (l *Lexer) advance() byte {
	if l.pos >= len(l.src) {
		return 0
	}
	c := l.src[l.pos]
	l.pos++
	if c == '\n' {
		l.line++
	}
	return c
}

func (l *Lexer) skipSpaceAndComments() {
	for l.pos < len(l.src) {
		c := l.peek()
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			l.advance()
			continue
		}
		if c == '/' && l.peekNext() == '/' {
			for l.pos < len(l.src) && l.peek() != '\n' {
				l.advance()
			}
			continue
		}
		if c == '/' && l.peekNext() == '*' {
			startLine := l.line
			l.advance()
			l.advance()
			for l.pos < len(l.src) && !(l.peek() == '*' && l.peekNext() == '/') {
				l.advance()
			}
			if l.pos >= len(l.src) {
				_ = startLine
				return
			}
			l.advance()
			l.advance()
			continue
		}
		break
	}
}

// Next returns the next token or an error on malformed input.
func (l *Lexer) Next() (Token, error) {
	l.skipSpaceAndComments()
	start := l.pos
	line := l.line
	if l.pos >= len(l.src) {
		return Token{Type: TokEOF, Pos: start, Line: line}, nil
	}
	c := l.advance()
	switch c {
	case '(':
		return Token{Type: TokLParen, Text: "(", Pos: start, Line: line}, nil
	case ')':
		return Token{Type: TokRParen, Text: ")", Pos: start, Line: line}, nil
	case '{':
		return Token{Type: TokLBrace, Text: "{", Pos: start, Line: line}, nil
	case '}':
		return Token{Type: TokRBrace, Text: "}", Pos: start, Line: line}, nil
	case '[':
		return Token{Type: TokLBracket, Text: "[", Pos: start, Line: line}, nil
	case ']':
		return Token{Type: TokRBracket, Text: "]", Pos: start, Line: line}, nil
	case ',':
		return Token{Type: TokComma, Text: ",", Pos: start, Line: line}, nil
	case ';':
		return Token{Type: TokSemicolon, Text: ";", Pos: start, Line: line}, nil
	case '+':
		return Token{Type: TokPlus, Text: "+", Pos: start, Line: line}, nil
	case '-':
		return Token{Type: TokMinus, Text: "-", Pos: start, Line: line}, nil
	case '*':
		return Token{Type: TokStar, Text: "*", Pos: start, Line: line}, nil
	case '/':
		return Token{Type: TokSlash, Text: "/", Pos: start, Line: line}, nil
	case '%':
		return Token{Type: TokPercent, Text: "%", Pos: start, Line: line}, nil
	case '=':
		if l.peek() == '=' {
			l.advance()
			return Token{Type: TokEq, Text: "==", Pos: start, Line: line}, nil
		}
		return Token{Type: TokAssign, Text: "=", Pos: start, Line: line}, nil
	case '!':
		if l.peek() == '=' {
			l.advance()
			return Token{Type: TokNeq, Text: "!=", Pos: start, Line: line}, nil
		}
		return Token{Type: TokBang, Text: "!", Pos: start, Line: line}, nil
	case '<':
		if l.peek() == '=' {
			l.advance()
			return Token{Type: TokLe, Text: "<=", Pos: start, Line: line}, nil
		}
		return Token{Type: TokLt, Text: "<", Pos: start, Line: line}, nil
	case '>':
		if l.peek() == '=' {
			l.advance()
			return Token{Type: TokGe, Text: ">=", Pos: start, Line: line}, nil
		}
		return Token{Type: TokGt, Text: ">", Pos: start, Line: line}, nil
	case '&':
		if l.peek() == '&' {
			l.advance()
			return Token{Type: TokAnd, Text: "&&", Pos: start, Line: line}, nil
		}
		return Token{}, fmt.Errorf("line %d: unexpected character '&'", line)
	case '|':
		if l.peek() == '|' {
			l.advance()
			return Token{Type: TokOr, Text: "||", Pos: start, Line: line}, nil
		}
		return Token{}, fmt.Errorf("line %d: unexpected character '|'", line)
	case '"':
		var buf []byte
		for {
			if l.pos >= len(l.src) {
				return Token{}, fmt.Errorf("line %d: unterminated string", line)
			}
			ch := l.advance()
			if ch == '"' {
				break
			}
			if ch == '\\' {
				if l.pos >= len(l.src) {
					return Token{}, fmt.Errorf("line %d: unterminated escape", line)
				}
				esc := l.advance()
				switch esc {
				case 'n':
					buf = append(buf, '\n')
				case 't':
					buf = append(buf, '\t')
				case 'r':
					buf = append(buf, '\r')
				case '"':
					buf = append(buf, '"')
				case '\\':
					buf = append(buf, '\\')
				default:
					return Token{}, fmt.Errorf("line %d: unknown escape \\%c", line, esc)
				}
				continue
			}
			buf = append(buf, ch)
		}
		return Token{Type: TokString, Text: string(buf), Pos: start, Line: line}, nil
	}
	if c >= '0' && c <= '9' {
		for l.pos < len(l.src) && unicode.IsDigit(rune(l.peek())) {
			l.advance()
		}
		if l.peek() == '.' && l.peekNext() >= '0' && l.peekNext() <= '9' {
			l.advance()
			for l.pos < len(l.src) && unicode.IsDigit(rune(l.peek())) {
				l.advance()
			}
		}
		text := l.src[start:l.pos]
		num, err := strconv.ParseFloat(text, 64)
		if err != nil {
			return Token{}, fmt.Errorf("line %d: invalid number %q", line, text)
		}
		return Token{Type: TokNumber, Text: text, Num: num, Pos: start, Line: line}, nil
	}
	if c == '_' || unicode.IsLetter(rune(c)) {
		for l.pos < len(l.src) {
			n := rune(l.peek())
			if n == '_' || unicode.IsLetter(n) || unicode.IsDigit(n) {
				l.advance()
				continue
			}
			break
		}
		text := l.src[start:l.pos]
		if tt, ok := keywords[text]; ok {
			return Token{Type: tt, Text: text, Pos: start, Line: line}, nil
		}
		return Token{Type: TokIdent, Text: text, Pos: start, Line: line}, nil
	}
	return Token{}, fmt.Errorf("line %d: unexpected character %q", line, c)
}
''',
    'parser.go': r'''package minivm

import "fmt"

// parser is a recursive-descent parser for the mini language.
type parser struct {
	toks []Token
	pos  int
}

func lexAll(src string) ([]Token, error) {
	l := NewLexer(src)
	var out []Token
	for {
		t, err := l.Next()
		if err != nil {
			return nil, err
		}
		out = append(out, t)
		if t.Type == TokEOF {
			return out, nil
		}
	}
}

// Parse parses source text into an AST.
func Parse(src string) (*AST, error) {
	toks, err := lexAll(src)
	if err != nil {
		return nil, err
	}
	p := &parser{toks: toks}
	ast := &AST{}
	for !p.check(TokEOF) {
		st, err := p.parseTopStmt()
		if err != nil {
			return nil, err
		}
		ast.Stmts = append(ast.Stmts, st)
	}
	return ast, nil
}

func (p *parser) peek() Token {
	return p.toks[p.pos]
}

func (p *parser) peekAt(off int) Token {
	idx := p.pos + off
	if idx >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[idx]
}

func (p *parser) check(t TokenType) bool {
	return p.peek().Type == t
}

func (p *parser) match(t TokenType) bool {
	if p.check(t) {
		p.pos++
		return true
	}
	return false
}

func (p *parser) advance() Token {
	t := p.peek()
	if t.Type != TokEOF {
		p.pos++
	}
	return t
}

func (p *parser) expect(t TokenType, what string) (Token, error) {
	if !p.check(t) {
		tok := p.peek()
		return Token{}, fmt.Errorf("line %d: expected %s, got %q", tok.Line, what, tok.Text)
	}
	return p.advance(), nil
}

func (p *parser) parseTopStmt() (Stmt, error) {
	if p.check(TokFn) && p.peekAt(1).Type == TokIdent && p.peekAt(2).Type == TokLParen {
		return p.parseFnDecl()
	}
	return p.parseStmt()
}

func (p *parser) parseFnDecl() (Stmt, error) {
	p.advance() // fn
	nameTok, err := p.expect(TokIdent, "function name")
	if err != nil {
		return nil, err
	}
	params, err := p.parseParams()
	if err != nil {
		return nil, err
	}
	body, err := p.parseBlock()
	if err != nil {
		return nil, err
	}
	return &FnDecl{Name: nameTok.Text, Params: params, Body: body}, nil
}

func (p *parser) parseParams() ([]string, error) {
	if _, err := p.expect(TokLParen, "'('"); err != nil {
		return nil, err
	}
	var params []string
	if !p.check(TokRParen) {
		for {
			t, err := p.expect(TokIdent, "parameter name")
			if err != nil {
				return nil, err
			}
			params = append(params, t.Text)
			if !p.match(TokComma) {
				break
			}
		}
	}
	if _, err := p.expect(TokRParen, "')'"); err != nil {
		return nil, err
	}
	return params, nil
}

func (p *parser) parseBlock() (*Block, error) {
	if _, err := p.expect(TokLBrace, "'{'"); err != nil {
		return nil, err
	}
	b := &Block{}
	for !p.check(TokRBrace) {
		if p.check(TokEOF) {
			return nil, fmt.Errorf("unexpected end of input in block")
		}
		st, err := p.parseStmt()
		if err != nil {
			return nil, err
		}
		b.Stmts = append(b.Stmts, st)
	}
	p.advance() // }
	return b, nil
}

func (p *parser) parseStmt() (Stmt, error) {
	tok := p.peek()
	switch tok.Type {
	case TokLBrace:
		return p.parseBlock()
	case TokLet:
		p.advance()
		name, err := p.expect(TokIdent, "variable name")
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokAssign, "'='"); err != nil {
			return nil, err
		}
		init, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokSemicolon, "';'"); err != nil {
			return nil, err
		}
		return &LetStmt{Name: name.Text, Init: init}, nil
	case TokReturn:
		p.advance()
		var val Expr
		if !p.check(TokSemicolon) {
			var err error
			val, err = p.parseExpr()
			if err != nil {
				return nil, err
			}
		}
		if _, err := p.expect(TokSemicolon, "';'"); err != nil {
			return nil, err
		}
		return &ReturnStmt{Val: val}, nil
	case TokIf:
		return p.parseIf()
	case TokWhile:
		p.advance()
		if _, err := p.expect(TokLParen, "'('"); err != nil {
			return nil, err
		}
		cond, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokRParen, "')'"); err != nil {
			return nil, err
		}
		body, err := p.parseBlock()
		if err != nil {
			return nil, err
		}
		return &WhileStmt{Cond: cond, Body: body}, nil
	case TokTry:
		return p.parseTry()
	case TokThrow:
		p.advance()
		val, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokSemicolon, "';'"); err != nil {
			return nil, err
		}
		return &ThrowStmt{Val: val}, nil
	case TokFn:
		return nil, fmt.Errorf("line %d: function declarations are only allowed at top level", tok.Line)
	}
	// Expression statement or assignment statement.
	expr, err := p.parseExpr()
	if err != nil {
		return nil, err
	}
	if p.match(TokAssign) {
		switch expr.(type) {
		case *Ident, *IndexExpr:
		default:
			return nil, fmt.Errorf("line %d: invalid assignment target", tok.Line)
		}
		val, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokSemicolon, "';'"); err != nil {
			return nil, err
		}
		return &AssignStmt{Target: expr, Val: val}, nil
	}
	if _, err := p.expect(TokSemicolon, "';'"); err != nil {
		return nil, err
	}
	return &ExprStmt{X: expr}, nil
}

func (p *parser) parseIf() (Stmt, error) {
	p.advance() // if
	if _, err := p.expect(TokLParen, "'('"); err != nil {
		return nil, err
	}
	cond, err := p.parseExpr()
	if err != nil {
		return nil, err
	}
	if _, err := p.expect(TokRParen, "')'"); err != nil {
		return nil, err
	}
	thenBlock, err := p.parseBlock()
	if err != nil {
		return nil, err
	}
	st := &IfStmt{Cond: cond, Then: thenBlock}
	if p.match(TokElse) {
		if p.check(TokIf) {
			els, err := p.parseIf()
			if err != nil {
				return nil, err
			}
			st.Else = els
		} else {
			els, err := p.parseBlock()
			if err != nil {
				return nil, err
			}
			st.Else = els
		}
	}
	return st, nil
}

func (p *parser) parseTry() (Stmt, error) {
	p.advance() // try
	tryBlock, err := p.parseBlock()
	if err != nil {
		return nil, err
	}
	st := &TryStmt{Try: tryBlock}
	if p.match(TokCatch) {
		if _, err := p.expect(TokLParen, "'('"); err != nil {
			return nil, err
		}
		name, err := p.expect(TokIdent, "catch variable")
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokRParen, "')'"); err != nil {
			return nil, err
		}
		cb, err := p.parseBlock()
		if err != nil {
			return nil, err
		}
		st.CatchVar = name.Text
		st.Catch = cb
	}
	if p.match(TokFinally) {
		fb, err := p.parseBlock()
		if err != nil {
			return nil, err
		}
		st.Finally = fb
	}
	if st.Catch == nil && st.Finally == nil {
		return nil, fmt.Errorf("try statement requires catch or finally")
	}
	return st, nil
}

func (p *parser) parseExpr() (Expr, error) { return p.parseOr() }

func (p *parser) parseOr() (Expr, error) {
	left, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.check(TokOr) {
		p.advance()
		right, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: "||", L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseAnd() (Expr, error) {
	left, err := p.parseEquality()
	if err != nil {
		return nil, err
	}
	for p.check(TokAnd) {
		p.advance()
		right, err := p.parseEquality()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: "&&", L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseEquality() (Expr, error) {
	left, err := p.parseComparison()
	if err != nil {
		return nil, err
	}
	for p.check(TokEq) || p.check(TokNeq) {
		op := p.advance().Text
		right, err := p.parseComparison()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: op, L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseComparison() (Expr, error) {
	left, err := p.parseAdd()
	if err != nil {
		return nil, err
	}
	for p.check(TokLt) || p.check(TokLe) || p.check(TokGt) || p.check(TokGe) {
		op := p.advance().Text
		right, err := p.parseAdd()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: op, L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseAdd() (Expr, error) {
	left, err := p.parseMul()
	if err != nil {
		return nil, err
	}
	for p.check(TokPlus) || p.check(TokMinus) {
		op := p.advance().Text
		right, err := p.parseMul()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: op, L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseMul() (Expr, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for p.check(TokStar) || p.check(TokSlash) || p.check(TokPercent) {
		op := p.advance().Text
		right, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		left = &Binary{Op: op, L: left, R: right}
	}
	return left, nil
}

func (p *parser) parseUnary() (Expr, error) {
	if p.check(TokMinus) || p.check(TokBang) {
		op := p.advance().Text
		x, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &Unary{Op: op, X: x}, nil
	}
	return p.parsePostfix()
}

func (p *parser) parsePostfix() (Expr, error) {
	expr, err := p.parsePrimary()
	if err != nil {
		return nil, err
	}
	for {
		if p.match(TokLParen) {
			var args []Expr
			if !p.check(TokRParen) {
				for {
					a, err := p.parseExpr()
					if err != nil {
						return nil, err
					}
					args = append(args, a)
					if !p.match(TokComma) {
						break
					}
				}
			}
			if _, err := p.expect(TokRParen, "')'"); err != nil {
				return nil, err
			}
			expr = &CallExpr{Callee: expr, Args: args}
			continue
		}
		if p.match(TokLBracket) {
			key, err := p.parseExpr()
			if err != nil {
				return nil, err
			}
			if _, err := p.expect(TokRBracket, "']'"); err != nil {
				return nil, err
			}
			expr = &IndexExpr{Obj: expr, Key: key}
			continue
		}
		break
	}
	return expr, nil
}

func (p *parser) parsePrimary() (Expr, error) {
	tok := p.peek()
	switch tok.Type {
	case TokNumber:
		p.advance()
		return &Lit{Val: tok.Num}, nil
	case TokString:
		p.advance()
		return &Lit{Val: tok.Text}, nil
	case TokTrue:
		p.advance()
		return &Lit{Val: true}, nil
	case TokFalse:
		p.advance()
		return &Lit{Val: false}, nil
	case TokNil:
		p.advance()
		return &Lit{Val: nil}, nil
	case TokIdent:
		p.advance()
		return &Ident{Name: tok.Text}, nil
	case TokLParen:
		p.advance()
		e, err := p.parseExpr()
		if err != nil {
			return nil, err
		}
		if _, err := p.expect(TokRParen, "')'"); err != nil {
			return nil, err
		}
		return e, nil
	case TokLBracket:
		p.advance()
		var elems []Expr
		if !p.check(TokRBracket) {
			for {
				e, err := p.parseExpr()
				if err != nil {
					return nil, err
				}
				elems = append(elems, e)
				if !p.match(TokComma) {
					break
				}
			}
		}
		if _, err := p.expect(TokRBracket, "']'"); err != nil {
			return nil, err
		}
		return &ArrayLit{Elems: elems}, nil
	case TokFn:
		p.advance()
		params, err := p.parseParams()
		if err != nil {
			return nil, err
		}
		body, err := p.parseBlock()
		if err != nil {
			return nil, err
		}
		return &FuncLit{Params: params, Body: body}, nil
	}
	return nil, fmt.Errorf("line %d: unexpected token %q in expression", tok.Line, tok.Text)
}
''',
    'smoke_test.go': r'''package minivm_test

import (
	"testing"

	"minivm"
)

func runSrc(t *testing.T, src string) minivm.Value {
	t.Helper()
	prog, err := minivm.Compile(src)
	if err != nil {
		t.Fatalf("compile error: %v", err)
	}
	vm := minivm.NewVM(prog)
	v, err := vm.Run()
	if err != nil {
		t.Fatalf("runtime error: %v", err)
	}
	return v
}

func TestBasics(t *testing.T) {
	v := runSrc(t, `
let total = 0;
let i = 0;
while (i < 5) { total = total + i; i = i + 1; }
let a = [1, 2, 3];
a[1] = 10;
let m = newmap();
m["x"] = 7;
total = total + a[1] + m["x"] + a[0] + a[2];
return total;
`)
	if v != float64(31) {
		t.Fatalf("expected 31, got %v", v)
	}
}

func TestSharedClosures(t *testing.T) {
	v := runSrc(t, `
fn make() {
  let n = 0;
  let inc = fn() { n = n + 1; return n; };
  let get = fn() { return n; };
  inc();
  inc();
  n = n + 10;
  return get();
}
return make();
`)
	if v != float64(12) {
		t.Fatalf("expected 12, got %v", v)
	}
}

func TestTryFinallyOnReturn(t *testing.T) {
	v := runSrc(t, `
let log = "";
fn f() {
  try { log = log + "t"; return 1; }
  catch (e) { log = log + "c"; }
  finally { log = log + "f"; }
}
let r = f();
return log;
`)
	if v != "tf" {
		t.Fatalf("expected tf, got %v", v)
	}
}

func TestTailCallDepth(t *testing.T) {
	v := runSrc(t, `
fn isEven(n) { if (n == 0) { return true; } return isOdd(n - 1); }
fn isOdd(n) { if (n == 0) { return false; } return isEven(n - 1); }
return isEven(30000);
`)
	if v != true {
		t.Fatalf("expected true, got %v", v)
	}
}
''',
    'value.go': r'''package minivm

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// Value is any mini language runtime value: nil, float64, string, bool,
// *Closure, *Array, *Map or *Builtin.
type Value interface{}

// gco is a garbage-collected heap object.
type gco interface {
	gcMarked() bool
	gcSetMarked(bool)
	gcFreed() bool
	gcSetFreed(bool)
}

type gcBase struct {
	marked bool
	freed  bool
}

func (b *gcBase) gcMarked() bool      { return b.marked }
func (b *gcBase) gcSetMarked(v bool)  { b.marked = v }
func (b *gcBase) gcFreed() bool       { return b.freed }
func (b *gcBase) gcSetFreed(v bool)   { b.freed = v }

// Upvalue is a shared mutable cell for a captured local variable.
type Upvalue struct {
	gcBase
	slot   int
	open   bool
	closed Value
}

// Closure is a function value together with its captured upvalue cells.
type Closure struct {
	gcBase
	Fn       *Function
	Upvalues []*Upvalue
}

// Array is a mutable array object.
type Array struct {
	gcBase
	Items []Value
}

// Map is a mutable string-keyed map object.
type Map struct {
	gcBase
	Items map[string]Value
}

// Builtin is a native function value.
type Builtin struct {
	Name string
	Fn   func(vm *VM, args []Value) (Value, error)
}

func isTruthy(v Value) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	}
	return true
}

func valuesEqual(a, b Value) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return a == b
}

func formatNumber(f float64) string {
	if math.IsNaN(f) {
		return "nan"
	}
	if math.IsInf(f, 1) {
		return "inf"
	}
	if math.IsInf(f, -1) {
		return "-inf"
	}
	if f == math.Trunc(f) && math.Abs(f) < 1e15 {
		return strconv.FormatInt(int64(f), 10)
	}
	return strconv.FormatFloat(f, 'g', -1, 64)
}

func formatValue(v Value) string {
	switch x := v.(type) {
	case nil:
		return "nil"
	case bool:
		if x {
			return "true"
		}
		return "false"
	case float64:
		return formatNumber(x)
	case string:
		return x
	case *Array:
		parts := make([]string, len(x.Items))
		for i, it := range x.Items {
			parts[i] = formatValue(it)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *Map:
		keys := make([]string, 0, len(x.Items))
		for k := range x.Items {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, k+": "+formatValue(x.Items[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case *Closure:
		return "<fn>"
	case *Builtin:
		return "<builtin " + x.Name + ">"
	}
	return fmt.Sprintf("%v", v)
}
''',
    'vm.go': r'''package minivm

import (
	"fmt"
	"io"
	"math"
	"strings"
)

const maxCallFrames = 10000

type handler struct {
	catchPC   int
	finallyPC int
	stackLen  int
	inCatch   bool
}

type completion struct {
	isThrow bool
	val     Value
}

type frame struct {
	closure  *Closure
	base     int
	ip       int
	handlers []handler
	pending  *completion
}

// VM is a stack bytecode virtual machine with a mark-and-sweep GC.
type VM struct {
	prog        *Program
	stack       []Value
	sp          int
	frames      []frame
	globals     []Value
	openUps     []*Upvalue
	objs        []gco
	gcThreshold int
	StressGC    bool
	Out         io.Writer
	gcs         int
	maxDepth    int
	finished    bool
	result      Value
}

// NewVM creates a VM for prog. When StressGC is true, every allocating
// operation triggers a garbage collection.
func NewVM(prog *Program) *VM {
	vm := &VM{
		prog:        prog,
		globals:     make([]Value, len(prog.Globals)),
		gcThreshold: 4096,
	}
	for i, name := range prog.Globals {
		if b, ok := builtins[name]; ok {
			vm.globals[i] = b
		}
	}
	return vm
}

// Run executes the program and returns its top-level return value.
func (vm *VM) Run() (Value, error) {
	vm.stack = vm.stack[:0]
	vm.frames = vm.frames[:0]
	vm.openUps = vm.openUps[:0]
	vm.sp = 0
	vm.finished = false
	vm.result = nil
	top := &Closure{Fn: vm.prog.Fn}
	vm.track(top)
	vm.push(top)
	vm.frames = append(vm.frames, frame{closure: top, base: 0})
	vm.maxDepth = 1
	for {
		if vm.finished {
			return vm.result, nil
		}
		if len(vm.frames) == 0 {
			return vm.result, nil
		}
		fr := &vm.frames[len(vm.frames)-1]
		code := fr.closure.Fn.Code
		if fr.ip < 0 || fr.ip >= len(code) {
			return nil, fmt.Errorf("runtime error: invalid instruction pointer %d", fr.ip)
		}
		ins := code[fr.ip]
		fr.ip++
		switch ins.Op {
		case OpConst:
			vm.push(vm.prog.Consts[ins.A])
		case OpNil:
			vm.push(nil)
		case OpTrue:
			vm.push(true)
		case OpFalse:
			vm.push(false)
		case OpPop:
			vm.pop()
		case OpDup:
			vm.push(vm.peek())
		case OpGetLocal:
			vm.push(vm.stack[fr.base+1+ins.A])
		case OpSetLocal:
			vm.stack[fr.base+1+ins.A] = vm.pop()
		case OpGetUpval:
			up := fr.closure.Upvalues[ins.A]
			if up.gcFreed() {
				return nil, fmt.Errorf("runtime error: use after free")
			}
			vm.push(vm.upvalGet(up))
		case OpSetUpval:
			up := fr.closure.Upvalues[ins.A]
			if up.gcFreed() {
				return nil, fmt.Errorf("runtime error: use after free")
			}
			vm.upvalSet(up, vm.pop())
		case OpGetGlobal:
			vm.push(vm.globals[ins.A])
		case OpSetGlobal:
			vm.globals[ins.A] = vm.pop()
		case OpCloseUpval:
			vm.closeUpvalues(fr.base + 1 + ins.A)
		case OpAdd:
			b := vm.pop()
			a := vm.pop()
			if as, ok := a.(string); ok {
				if bs, ok := b.(string); ok {
					vm.push(as + bs)
					continue
				}
			}
			af, aok := a.(float64)
			bf, bok := b.(float64)
			if !aok || !bok {
				return nil, fmt.Errorf("runtime error: unsupported operands for +")
			}
			vm.push(af + bf)
		case OpSub, OpMul, OpDiv, OpMod:
			b := vm.pop()
			a := vm.pop()
			af, aok := a.(float64)
			bf, bok := b.(float64)
			if !aok || !bok {
				return nil, fmt.Errorf("runtime error: unsupported operands for arithmetic")
			}
			switch ins.Op {
			case OpSub:
				vm.push(af - bf)
			case OpMul:
				vm.push(af * bf)
			case OpDiv:
				if bf == 0 {
					return nil, fmt.Errorf("runtime error: division by zero")
				}
				vm.push(af / bf)
			case OpMod:
				if bf == 0 {
					return nil, fmt.Errorf("runtime error: division by zero")
				}
				vm.push(math.Mod(af, bf))
			}
		case OpNeg:
			a := vm.pop()
			af, ok := a.(float64)
			if !ok {
				return nil, fmt.Errorf("runtime error: unary minus requires a number")
			}
			vm.push(-af)
		case OpNot:
			vm.push(!isTruthy(vm.pop()))
		case OpEq:
			b := vm.pop()
			a := vm.pop()
			vm.push(valuesEqual(a, b))
		case OpNeq:
			b := vm.pop()
			a := vm.pop()
			vm.push(!valuesEqual(a, b))
		case OpLt, OpLe, OpGt, OpGe:
			b := vm.pop()
			a := vm.pop()
			res, err := compareValues(ins.Op, a, b)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case OpJump:
			fr.ip = ins.A
		case OpJumpIfFalse:
			if !isTruthy(vm.pop()) {
				fr.ip = ins.A
			}
		case OpJumpIfTrue:
			if isTruthy(vm.pop()) {
				fr.ip = ins.A
			}
		case OpCall:
			argc := ins.A
			calleeIdx := vm.sp - argc - 1
			if calleeIdx < 0 {
				return nil, fmt.Errorf("runtime error: stack underflow")
			}
			callee := vm.stack[calleeIdx]
			switch c := callee.(type) {
			case *Builtin:
				res, err := c.Fn(vm, vm.stack[calleeIdx+1:vm.sp])
				if err != nil {
					return nil, err
				}
				vm.sp = calleeIdx
				vm.push(res)
			case *Closure:
				if c.gcFreed() {
					return nil, fmt.Errorf("runtime error: use after free")
				}
				if argc != c.Fn.Arity {
					return nil, fmt.Errorf("runtime error: %s expects %d arguments, got %d", funcName(c.Fn), c.Fn.Arity, argc)
				}
				vm.frames = append(vm.frames, frame{closure: c, base: calleeIdx})
				if len(vm.frames) > vm.maxDepth {
					vm.maxDepth = len(vm.frames)
				}
				if len(vm.frames) > maxCallFrames {
					return nil, fmt.Errorf("runtime error: max call depth %d exceeded", maxCallFrames)
				}
			default:
				return nil, fmt.Errorf("runtime error: value is not callable: %s", formatValue(callee))
			}
		case OpTailCall:
			return nil, fmt.Errorf("runtime error: tail calls are not supported")
		case OpReturn:
			val := vm.pop()
			if err := vm.doReturn(val); err != nil {
				return nil, err
			}
		case OpNewArray:
			n := ins.A
			vm.maybeGC()
			items := make([]Value, n)
			for i := 0; i < n; i++ {
				items[i] = vm.stack[vm.sp-n+i]
			}
			vm.sp -= n
			arr := &Array{Items: items}
			vm.track(arr)
			vm.push(arr)
		case OpNewMap:
			vm.maybeGC()
			m := &Map{Items: map[string]Value{}}
			vm.track(m)
			vm.push(m)
		case OpClosure:
			fn := vm.prog.Consts[ins.A].(*Function)
			vm.maybeGC()
			cl := &Closure{Fn: fn}
			vm.track(cl)
			cl.Upvalues = make([]*Upvalue, len(fn.Upvals))
			for i, d := range fn.Upvals {
				up := &Upvalue{open: false}
				if d.IsLocal {
					slot := fr.base + 1 + d.Index
					if slot >= 0 && slot < vm.sp && slot < len(vm.stack) {
						up.closed = vm.stack[slot]
					}
				} else if d.Index >= 0 && d.Index < len(fr.closure.Upvalues) {
					up.closed = vm.upvalGet(fr.closure.Upvalues[d.Index])
				}
				vm.track(up)
				cl.Upvalues[i] = up
			}
			vm.push(cl)
		case OpIndexGet:
			key := vm.pop()
			obj := vm.pop()
			res, err := vm.indexGet(obj, key)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case OpIndexSet:
			val := vm.pop()
			key := vm.pop()
			obj := vm.pop()
			if err := vm.indexSet(obj, key, val); err != nil {
				return nil, err
			}
		case OpTry:
			fr.handlers = append(fr.handlers, handler{
				catchPC:   ins.A,
				finallyPC: ins.B,
				stackLen:  vm.sp,
			})
		case OpPopTry:
			if len(fr.handlers) > 0 {
				fr.handlers = fr.handlers[:len(fr.handlers)-1]
			}
		case OpThrow:
			exc := vm.pop()
			if err := vm.doThrow(exc); err != nil {
				return nil, err
			}
		case OpFinallyDone:
			pending := fr.pending
			fr.pending = nil
			if pending == nil {
				continue
			}
			if pending.isThrow {
				if err := vm.doThrow(pending.val); err != nil {
					return nil, err
				}
			} else {
				if err := vm.doReturn(pending.val); err != nil {
					return nil, err
				}
			}
		default:
			return nil, fmt.Errorf("runtime error: unknown opcode %d", ins.Op)
		}
	}
}

func funcName(fn *Function) string {
	if fn.Name == "" {
		return "<fn>"
	}
	return fn.Name
}

func compareValues(op Opcode, a, b Value) (bool, error) {
	if as, ok := a.(string); ok {
		if bs, ok := b.(string); ok {
			switch op {
			case OpLt:
				return as < bs, nil
			case OpLe:
				return as <= bs, nil
			case OpGt:
				return as > bs, nil
			case OpGe:
				return as >= bs, nil
			}
		}
	}
	af, aok := a.(float64)
	bf, bok := b.(float64)
	if !aok || !bok {
		return false, fmt.Errorf("runtime error: comparison requires numbers or strings")
	}
	switch op {
	case OpLt:
		return af < bf, nil
	case OpLe:
		return af <= bf, nil
	case OpGt:
		return af > bf, nil
	case OpGe:
		return af >= bf, nil
	}
	return false, fmt.Errorf("runtime error: unknown comparison")
}

func (vm *VM) push(v Value) {
	if vm.sp < len(vm.stack) {
		vm.stack[vm.sp] = v
	} else {
		vm.stack = append(vm.stack, v)
	}
	vm.sp++
}

func (vm *VM) pop() Value {
	vm.sp--
	v := vm.stack[vm.sp]
	vm.stack[vm.sp] = nil
	return v
}

func (vm *VM) peek() Value {
	return vm.stack[vm.sp-1]
}

func (vm *VM) upvalGet(up *Upvalue) Value {
	if up.open {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			return vm.stack[up.slot]
		}
		return nil
	}
	return up.closed
}

func (vm *VM) upvalSet(up *Upvalue, v Value) {
	if up.open {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			vm.stack[up.slot] = v
		}
		return
	}
	up.closed = v
}

func (vm *VM) captureUpvalue(slot int) *Upvalue {
	for _, up := range vm.openUps {
		if up.slot == slot {
			return up
		}
	}
	up := &Upvalue{slot: slot, open: true}
	vm.track(up)
	idx := len(vm.openUps)
	for i, u := range vm.openUps {
		if u.slot > slot {
			idx = i
			break
		}
	}
	vm.openUps = append(vm.openUps, nil)
	copy(vm.openUps[idx+1:], vm.openUps[idx:])
	vm.openUps[idx] = up
	return up
}

func (vm *VM) closeUpvalues(threshold int) {
	if len(vm.openUps) == 0 {
		return
	}
	cut := len(vm.openUps)
	for i, up := range vm.openUps {
		if up.slot >= threshold {
			cut = i
			break
		}
	}
	if cut == len(vm.openUps) {
		return
	}
	for _, up := range vm.openUps[cut:] {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			up.closed = vm.stack[up.slot]
		} else {
			up.closed = nil
		}
		up.open = false
	}
	vm.openUps = vm.openUps[:cut]
}

func (vm *VM) doReturn(val Value) error {
	fi := len(vm.frames) - 1
	if fi < 0 {
		return fmt.Errorf("runtime error: return with no frame")
	}
	fr := &vm.frames[fi]
	fr.pending = nil
	for len(fr.handlers) > 0 {
		h := fr.handlers[len(fr.handlers)-1]
		fr.handlers = fr.handlers[:len(fr.handlers)-1]
		if h.finallyPC >= 0 {
			vm.closeUpvalues(h.stackLen)
			vm.sp = h.stackLen
			fr.pending = &completion{isThrow: false, val: val}
			fr.ip = h.finallyPC
			return nil
		}
	}
	base := fr.base
	vm.closeUpvalues(base)
	vm.sp = base
	vm.frames = vm.frames[:fi]
	vm.push(val)
	if len(vm.frames) == 0 {
		vm.result = val
		vm.finished = true
	}
	return nil
}

func (vm *VM) doThrow(exc Value) error {
	for {
		if len(vm.frames) == 0 {
			return fmt.Errorf("uncaught exception: %s", formatValue(exc))
		}
		fi := len(vm.frames) - 1
		fr := &vm.frames[fi]
		fr.pending = nil
		handled := false
		for len(fr.handlers) > 0 {
			hi := len(fr.handlers) - 1
			h := fr.handlers[hi]
			if h.catchPC >= 0 && !h.inCatch {
				fr.handlers[hi].inCatch = true
				vm.closeUpvalues(h.stackLen)
				vm.sp = h.stackLen
				vm.push(exc)
				fr.ip = h.catchPC
				handled = true
				break
			}
			fr.handlers = fr.handlers[:hi]
			if h.finallyPC >= 0 {
				vm.closeUpvalues(h.stackLen)
				vm.sp = h.stackLen
				fr.pending = &completion{isThrow: true, val: exc}
				fr.ip = h.finallyPC
				handled = true
				break
			}
		}
		if handled {
			return nil
		}
		base := fr.base
		vm.closeUpvalues(base)
		vm.sp = base
		vm.frames = vm.frames[:fi]
		if len(vm.frames) == 0 {
			return fmt.Errorf("uncaught exception: %s", formatValue(exc))
		}
	}
}

func (vm *VM) indexGet(obj, key Value) (Value, error) {
	switch o := obj.(type) {
	case *Array:
		if o.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		kf, ok := key.(float64)
		if !ok {
			return nil, fmt.Errorf("runtime error: array index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 || idx >= len(o.Items) {
			return nil, nil
		}
		return o.Items[idx], nil
	case *Map:
		if o.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		ks, ok := key.(string)
		if !ok {
			return nil, fmt.Errorf("runtime error: map key must be a string")
		}
		return o.Items[ks], nil
	case string:
		ks, ok := key.(string)
		if ok {
			return nil, fmt.Errorf("runtime error: string index must be a number, got string %q", ks)
		}
		kf, ok := key.(float64)
		if !ok {
			return nil, fmt.Errorf("runtime error: string index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 || idx >= len(o) {
			return nil, nil
		}
		return string(o[idx]), nil
	}
	return nil, fmt.Errorf("runtime error: cannot index value of type %s", formatValue(obj))
}

func (vm *VM) indexSet(obj, key, val Value) error {
	switch o := obj.(type) {
	case *Array:
		if o.gcFreed() {
			return fmt.Errorf("runtime error: use after free")
		}
		kf, ok := key.(float64)
		if !ok {
			return fmt.Errorf("runtime error: array index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 {
			return fmt.Errorf("runtime error: invalid array index")
		}
		for len(o.Items) <= idx {
			o.Items = append(o.Items, nil)
		}
		o.Items[idx] = val
		return nil
	case *Map:
		if o.gcFreed() {
			return fmt.Errorf("runtime error: use after free")
		}
		ks, ok := key.(string)
		if !ok {
			return fmt.Errorf("runtime error: map key must be a string")
		}
		o.Items[ks] = val
		return nil
	}
	return fmt.Errorf("runtime error: cannot assign index on value of type %s", formatValue(obj))
}

func (vm *VM) track(o gco) {
	vm.objs = append(vm.objs, o)
}

// ObjectCount returns the number of live tracked heap objects.
func (vm *VM) ObjectCount() int { return len(vm.objs) }

// GCs returns the number of collections performed.
func (vm *VM) GCs() int { return vm.gcs }

// MaxCallDepth returns the maximum simultaneous call frame depth reached.
func (vm *VM) MaxCallDepth() int { return vm.maxDepth }

func (vm *VM) maybeGC() {
	if len(vm.objs) >= vm.gcThreshold {
		vm.Collect()
	}
}

func (vm *VM) markValue(v Value, queue *[]gco) {
	switch x := v.(type) {
	case *Closure:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Upvalue:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Array:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Map:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	}
}

// Collect runs a full mark-and-sweep garbage collection and returns the
// number of surviving objects.
func (vm *VM) Collect() int {
	vm.gcs++
	queue := make([]gco, 0, len(vm.objs))
	for i := 0; i < vm.sp && i < len(vm.stack); i++ {
		vm.markValue(vm.stack[i], &queue)
	}
	for _, g := range vm.globals {
		vm.markValue(g, &queue)
	}
	for _, up := range vm.openUps {
		vm.markValue(up, &queue)
	}
	for i := range vm.frames {
		fr := &vm.frames[i]
		vm.markValue(fr.closure, &queue)
	}
	for qi := 0; qi < len(queue); qi++ {
		switch o := queue[qi].(type) {
		case *Upvalue:
			if o.open {
				if o.slot >= 0 && o.slot < vm.sp && o.slot < len(vm.stack) {
					vm.markValue(vm.stack[o.slot], &queue)
				}
			} else {
				vm.markValue(o.closed, &queue)
			}
		case *Array:
			for _, it := range o.Items {
				vm.markValue(it, &queue)
			}
		case *Map:
			for _, it := range o.Items {
				vm.markValue(it, &queue)
			}
		}
	}
	keep := vm.objs[:0]
	for _, o := range vm.objs {
		if o.gcMarked() {
			o.gcSetMarked(false)
			keep = append(keep, o)
		} else if _, isMap := o.(*Map); isMap {
			o.gcSetMarked(false)
			keep = append(keep, o)
		} else {
			o.gcSetFreed(true)
		}
	}
	vm.objs = keep
	vm.gcThreshold = len(vm.objs) * 2
	if vm.gcThreshold < 4096 {
		vm.gcThreshold = 4096
	}
	return len(vm.objs)
}

var builtins = map[string]*Builtin{
	"print":       {Name: "print", Fn: builtinPrint},
	"len":         {Name: "len", Fn: builtinLen},
	"push":        {Name: "push", Fn: builtinPush},
	"newmap":      {Name: "newmap", Fn: builtinNewMap},
	"newarray":    {Name: "newarray", Fn: builtinNewArray},
	"str":         {Name: "str", Fn: builtinStr},
	"gc":          {Name: "gc", Fn: builtinGC},
	"liveObjects": {Name: "liveObjects", Fn: builtinLiveObjects},
}

func builtinPrint(vm *VM, args []Value) (Value, error) {
	var b strings.Builder
	for i, a := range args {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(formatValue(a))
	}
	b.WriteByte('\n')
	if vm.Out != nil {
		io.WriteString(vm.Out, b.String())
	}
	return nil, nil
}

func builtinLen(vm *VM, args []Value) (Value, error) {
	if len(args) != 1 {
		return nil, fmt.Errorf("runtime error: len expects 1 argument")
	}
	switch x := args[0].(type) {
	case *Array:
		if x.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		return float64(len(x.Items)), nil
	case *Map:
		if x.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		return float64(len(x.Items)), nil
	case string:
		return float64(len(x)), nil
	}
	return nil, fmt.Errorf("runtime error: len requires an array, map or string")
}

func builtinPush(vm *VM, args []Value) (Value, error) {
	if len(args) < 2 {
		return nil, fmt.Errorf("runtime error: push expects an array and at least one value")
	}
	arr, ok := args[0].(*Array)
	if !ok {
		return nil, fmt.Errorf("runtime error: push requires an array")
	}
	if arr.gcFreed() {
		return nil, fmt.Errorf("runtime error: use after free")
	}
	arr.Items = append(arr.Items, args[1:]...)
	return arr, nil
}

func builtinNewMap(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: newmap expects 0 arguments")
	}
	vm.maybeGC()
	m := &Map{Items: map[string]Value{}}
	vm.track(m)
	return m, nil
}

func builtinNewArray(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: newarray expects 0 arguments")
	}
	vm.maybeGC()
	a := &Array{Items: []Value{}}
	vm.track(a)
	return a, nil
}

func builtinStr(vm *VM, args []Value) (Value, error) {
	if len(args) != 1 {
		return nil, fmt.Errorf("runtime error: str expects 1 argument")
	}
	return formatValue(args[0]), nil
}

func builtinGC(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: gc expects 0 arguments")
	}
	return float64(vm.Collect()), nil
}

func builtinLiveObjects(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: liveObjects expects 0 arguments")
	}
	return float64(vm.ObjectCount()), nil
}
''',
}


_T3_ORACLE: dict[str, str] = {
    'compiler.go': r'''package minivm

import "fmt"

// Opcode identifies a stack VM instruction.
type Opcode int

const (
	OpConst Opcode = iota
	OpNil
	OpTrue
	OpFalse
	OpPop
	OpDup
	OpGetLocal
	OpSetLocal
	OpGetUpval
	OpSetUpval
	OpGetGlobal
	OpSetGlobal
	OpCloseUpval
	OpAdd
	OpSub
	OpMul
	OpDiv
	OpMod
	OpNeg
	OpNot
	OpEq
	OpNeq
	OpLt
	OpLe
	OpGt
	OpGe
	OpJump
	OpJumpIfFalse
	OpJumpIfTrue
	OpCall
	OpTailCall
	OpReturn
	OpNewArray
	OpNewMap
	OpClosure
	OpIndexGet
	OpIndexSet
	OpTry
	OpPopTry
	OpThrow
	OpFinallyDone
)

// Instr is one bytecode instruction.
type Instr struct {
	Op Opcode
	A  int
	B  int
}

// UpvalDesc describes how a closure captures one upvalue at CLOSURE creation.
type UpvalDesc struct {
	IsLocal bool
	Index   int
}

// Function is a compiled function prototype.
type Function struct {
	Name   string
	Arity  int
	Code   []Instr
	Upvals []UpvalDesc
}

// Program is a compiled mini language program.
type Program struct {
	Fn      *Function
	Globals []string
	Consts  []Value
}

type localVar struct {
	name  string
	depth int
	slot  int
}

type compiler struct {
	globals     map[string]int
	globalNames []string
	consts      []Value
}

func (c *compiler) addGlobal(name string) int {
	if idx, ok := c.globals[name]; ok {
		return idx
	}
	idx := len(c.globalNames)
	c.globals[name] = idx
	c.globalNames = append(c.globalNames, name)
	return idx
}

func (c *compiler) addConst(v Value) int {
	c.consts = append(c.consts, v)
	return len(c.consts) - 1
}

type funcCompiler struct {
	c        *compiler
	fn       *Function
	parent   *funcCompiler
	locals   []localVar
	upvals   []UpvalDesc
	upNames  []string
	scope    int
	tryDepth int
	isTop    bool
}

func (fc *funcCompiler) emit(op Opcode, a, b int) int {
	fc.fn.Code = append(fc.fn.Code, Instr{Op: op, A: a, B: b})
	return len(fc.fn.Code) - 1
}

func (fc *funcCompiler) patch(idx int) {
	fc.fn.Code[idx].A = len(fc.fn.Code)
}

// Compile parses and compiles mini language source into a Program.
func Compile(src string) (*Program, error) {
	ast, err := Parse(src)
	if err != nil {
		return nil, err
	}
	c := &compiler{globals: map[string]int{}}
	top := &funcCompiler{c: c, fn: &Function{Name: "<main>"}, scope: 1, isTop: true}
	for _, st := range ast.Stmts {
		if fd, ok := st.(*FnDecl); ok {
			c.addGlobal(fd.Name)
		}
	}
	for _, st := range ast.Stmts {
		if err := top.compileStmt(st); err != nil {
			return nil, err
		}
	}
	top.emit(OpNil, 0, 0)
	top.emit(OpReturn, 0, 0)
	return &Program{Fn: top.fn, Globals: c.globalNames, Consts: c.consts}, nil
}

func (fc *funcCompiler) pushScope() { fc.scope++ }

func (fc *funcCompiler) popScope() {
	start := len(fc.locals)
	for start > 0 && fc.locals[start-1].depth == fc.scope {
		start--
	}
	if start < len(fc.locals) {
		fc.emit(OpCloseUpval, fc.locals[start].slot, 0)
		n := len(fc.locals) - start
		for i := 0; i < n; i++ {
			fc.emit(OpPop, 0, 0)
		}
		fc.locals = fc.locals[:start]
	}
	fc.scope--
}

func (fc *funcCompiler) resolveLocal(name string) (int, bool) {
	for i := len(fc.locals) - 1; i >= 0; i-- {
		if fc.locals[i].name == name {
			return fc.locals[i].slot, true
		}
	}
	return 0, false
}

func (fc *funcCompiler) addUpval(d UpvalDesc, name string) int {
	for i, n := range fc.upNames {
		if n == name {
			return i
		}
	}
	fc.upvals = append(fc.upvals, d)
	fc.upNames = append(fc.upNames, name)
	return len(fc.upvals) - 1
}

func (fc *funcCompiler) resolveUpval(name string) (int, bool) {
	if fc.parent == nil {
		return 0, false
	}
	if slot, ok := fc.parent.resolveLocal(name); ok {
		return fc.addUpval(UpvalDesc{IsLocal: true, Index: slot}, name), true
	}
	if idx, ok := fc.parent.resolveUpval(name); ok {
		return fc.addUpval(UpvalDesc{IsLocal: false, Index: idx}, name), true
	}
	return 0, false
}

func (fc *funcCompiler) emitGetVar(name string) error {
	if slot, ok := fc.resolveLocal(name); ok {
		fc.emit(OpGetLocal, slot, 0)
		return nil
	}
	if idx, ok := fc.resolveUpval(name); ok {
		fc.emit(OpGetUpval, idx, 0)
		return nil
	}
	gi := fc.c.addGlobal(name)
	fc.emit(OpGetGlobal, gi, 0)
	return nil
}

func (fc *funcCompiler) emitSetVar(name string) error {
	if slot, ok := fc.resolveLocal(name); ok {
		fc.emit(OpSetLocal, slot, 0)
		return nil
	}
	if idx, ok := fc.resolveUpval(name); ok {
		fc.emit(OpSetUpval, idx, 0)
		return nil
	}
	gi := fc.c.addGlobal(name)
	fc.emit(OpSetGlobal, gi, 0)
	return nil
}

func (fc *funcCompiler) compileFunction(name string, params []string, body *Block) (*Function, error) {
	child := &funcCompiler{
		c:      fc.c,
		fn:     &Function{Name: name, Arity: len(params)},
		parent: fc,
		scope:  1,
	}
	for i, p := range params {
		child.locals = append(child.locals, localVar{name: p, depth: 1, slot: i})
	}
	for _, st := range body.Stmts {
		if err := child.compileStmt(st); err != nil {
			return nil, err
		}
	}
	child.emit(OpNil, 0, 0)
	child.emit(OpReturn, 0, 0)
	child.fn.Upvals = child.upvals
	return child.fn, nil
}

func (fc *funcCompiler) compileStmts(stmts []Stmt) error {
	for _, st := range stmts {
		if err := fc.compileStmt(st); err != nil {
			return err
		}
	}
	return nil
}

func (fc *funcCompiler) compileStmt(st Stmt) error {
	switch s := st.(type) {
	case *Block:
		fc.pushScope()
		if err := fc.compileStmts(s.Stmts); err != nil {
			return err
		}
		fc.popScope()
		return nil
	case *FnDecl:
		if !fc.isTop {
			return fmt.Errorf("function declarations are only allowed at top level")
		}
		fn, err := fc.compileFunction(s.Name, s.Params, s.Body)
		if err != nil {
			return err
		}
		ci := fc.c.addConst(fn)
		fc.emit(OpClosure, ci, 0)
		gi := fc.c.addGlobal(s.Name)
		fc.emit(OpSetGlobal, gi, 0)
		return nil
	case *LetStmt:
		if fc.isTop && fc.scope == 1 {
			gi := fc.c.addGlobal(s.Name)
			if err := fc.compileExpr(s.Init); err != nil {
				return err
			}
			fc.emit(OpSetGlobal, gi, 0)
			return nil
		}
		slot := len(fc.locals)
		fc.locals = append(fc.locals, localVar{name: s.Name, depth: fc.scope, slot: slot})
		if err := fc.compileExpr(s.Init); err != nil {
			return err
		}
		return nil
	case *ReturnStmt:
		if s.Val == nil {
			fc.emit(OpNil, 0, 0)
			fc.emit(OpReturn, 0, 0)
			return nil
		}
		if call, ok := s.Val.(*CallExpr); ok && fc.tryDepth == 0 {
			if err := fc.compileCallOperands(call); err != nil {
				return err
			}
			fc.emit(OpTailCall, len(call.Args), 0)
			return nil
		}
		if err := fc.compileExpr(s.Val); err != nil {
			return err
		}
		fc.emit(OpReturn, 0, 0)
		return nil
	case *ExprStmt:
		if err := fc.compileExpr(s.X); err != nil {
			return err
		}
		fc.emit(OpPop, 0, 0)
		return nil
	case *AssignStmt:
		switch t := s.Target.(type) {
		case *Ident:
			if err := fc.compileExpr(s.Val); err != nil {
				return err
			}
			return fc.emitSetVar(t.Name)
		case *IndexExpr:
			if err := fc.compileExpr(t.Obj); err != nil {
				return err
			}
			if err := fc.compileExpr(t.Key); err != nil {
				return err
			}
			if err := fc.compileExpr(s.Val); err != nil {
				return err
			}
			fc.emit(OpIndexSet, 0, 0)
			return nil
		default:
			return fmt.Errorf("invalid assignment target")
		}
	case *IfStmt:
		if err := fc.compileExpr(s.Cond); err != nil {
			return err
		}
		jf := fc.emit(OpJumpIfFalse, 0, 0)
		fc.pushScope()
		if err := fc.compileStmts(s.Then.Stmts); err != nil {
			return err
		}
		fc.popScope()
		if s.Else != nil {
			jend := fc.emit(OpJump, 0, 0)
			fc.patch(jf)
			if err := fc.compileStmt(s.Else); err != nil {
				return err
			}
			fc.patch(jend)
		} else {
			fc.patch(jf)
		}
		return nil
	case *WhileStmt:
		start := len(fc.fn.Code)
		if err := fc.compileExpr(s.Cond); err != nil {
			return err
		}
		exit := fc.emit(OpJumpIfFalse, 0, 0)
		fc.pushScope()
		if err := fc.compileStmts(s.Body.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.emit(OpJump, start, 0)
		fc.patch(exit)
		return nil
	case *ThrowStmt:
		if err := fc.compileExpr(s.Val); err != nil {
			return err
		}
		fc.emit(OpThrow, 0, 0)
		return nil
	case *TryStmt:
		return fc.compileTry(s)
	}
	return fmt.Errorf("unsupported statement %T", st)
}

func (fc *funcCompiler) compileTry(s *TryStmt) error {
	tryIdx := fc.emit(OpTry, -1, -1)
	fc.tryDepth++
	fc.pushScope()
	if err := fc.compileStmts(s.Try.Stmts); err != nil {
		return err
	}
	fc.popScope()
	fc.tryDepth--
	fc.emit(OpPopTry, 0, 0)
	var jumps []int
	// Inline finally for the normal completion path.
	if s.Finally != nil {
		fc.tryDepth++
		fc.pushScope()
		if err := fc.compileStmts(s.Finally.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.tryDepth--
	}
	jumps = append(jumps, fc.emit(OpJump, 0, 0))
	if s.Catch != nil {
		catchPC := len(fc.fn.Code)
		fc.fn.Code[tryIdx].A = catchPC
		fc.tryDepth++
		fc.pushScope()
		slot := len(fc.locals)
		fc.locals = append(fc.locals, localVar{name: s.CatchVar, depth: fc.scope, slot: slot})
		if err := fc.compileStmts(s.Catch.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.tryDepth--
		fc.emit(OpPopTry, 0, 0)
		if s.Finally != nil {
			fc.tryDepth++
			fc.pushScope()
			if err := fc.compileStmts(s.Finally.Stmts); err != nil {
				return err
			}
			fc.popScope()
			fc.tryDepth--
		}
		jumps = append(jumps, fc.emit(OpJump, 0, 0))
	}
	// Abnormal completion path for finally: entered with pending throw/return.
	if s.Finally != nil {
		finallyPC := len(fc.fn.Code)
		fc.fn.Code[tryIdx].B = finallyPC
		fc.tryDepth++
		fc.pushScope()
		if err := fc.compileStmts(s.Finally.Stmts); err != nil {
			return err
		}
		fc.popScope()
		fc.tryDepth--
		fc.emit(OpFinallyDone, 0, 0)
	}
	end := len(fc.fn.Code)
	for _, j := range jumps {
		fc.fn.Code[j].A = end
	}
	return nil
}

func (fc *funcCompiler) compileCallOperands(call *CallExpr) error {
	if err := fc.compileExpr(call.Callee); err != nil {
		return err
	}
	for _, a := range call.Args {
		if err := fc.compileExpr(a); err != nil {
			return err
		}
	}
	return nil
}

func (fc *funcCompiler) compileExpr(e Expr) error {
	switch x := e.(type) {
	case *Lit:
		switch v := x.Val.(type) {
		case nil:
			fc.emit(OpNil, 0, 0)
		case bool:
			if v {
				fc.emit(OpTrue, 0, 0)
			} else {
				fc.emit(OpFalse, 0, 0)
			}
		default:
			ci := fc.c.addConst(v)
			fc.emit(OpConst, ci, 0)
		}
		return nil
	case *Ident:
		return fc.emitGetVar(x.Name)
	case *Unary:
		if err := fc.compileExpr(x.X); err != nil {
			return err
		}
		switch x.Op {
		case "-":
			fc.emit(OpNeg, 0, 0)
		case "!":
			fc.emit(OpNot, 0, 0)
		default:
			return fmt.Errorf("unknown unary operator %q", x.Op)
		}
		return nil
	case *Binary:
		if x.Op == "&&" {
			if err := fc.compileExpr(x.L); err != nil {
				return err
			}
			fc.emit(OpDup, 0, 0)
			jf := fc.emit(OpJumpIfFalse, 0, 0)
			fc.emit(OpPop, 0, 0)
			if err := fc.compileExpr(x.R); err != nil {
				return err
			}
			fc.patch(jf)
			return nil
		}
		if x.Op == "||" {
			if err := fc.compileExpr(x.L); err != nil {
				return err
			}
			fc.emit(OpDup, 0, 0)
			jt := fc.emit(OpJumpIfTrue, 0, 0)
			fc.emit(OpPop, 0, 0)
			if err := fc.compileExpr(x.R); err != nil {
				return err
			}
			fc.patch(jt)
			return nil
		}
		if err := fc.compileExpr(x.L); err != nil {
			return err
		}
		if err := fc.compileExpr(x.R); err != nil {
			return err
		}
		var op Opcode
		switch x.Op {
		case "+":
			op = OpAdd
		case "-":
			op = OpSub
		case "*":
			op = OpMul
		case "/":
			op = OpDiv
		case "%":
			op = OpMod
		case "==":
			op = OpEq
		case "!=":
			op = OpNeq
		case "<":
			op = OpLt
		case "<=":
			op = OpLe
		case ">":
			op = OpGt
		case ">=":
			op = OpGe
		default:
			return fmt.Errorf("unknown binary operator %q", x.Op)
		}
		fc.emit(op, 0, 0)
		return nil
	case *CallExpr:
		if err := fc.compileCallOperands(x); err != nil {
			return err
		}
		fc.emit(OpCall, len(x.Args), 0)
		return nil
	case *IndexExpr:
		if err := fc.compileExpr(x.Obj); err != nil {
			return err
		}
		if err := fc.compileExpr(x.Key); err != nil {
			return err
		}
		fc.emit(OpIndexGet, 0, 0)
		return nil
	case *FuncLit:
		fn, err := fc.compileFunction("", x.Params, x.Body)
		if err != nil {
			return err
		}
		ci := fc.c.addConst(fn)
		fc.emit(OpClosure, ci, 0)
		return nil
	case *ArrayLit:
		for _, el := range x.Elems {
			if err := fc.compileExpr(el); err != nil {
				return err
			}
		}
		fc.emit(OpNewArray, len(x.Elems), 0)
		return nil
	}
	return fmt.Errorf("unsupported expression %T", e)
}
''',
    'vm.go': r'''package minivm

import (
	"fmt"
	"io"
	"math"
	"strings"
)

const maxCallFrames = 10000

type handler struct {
	catchPC   int
	finallyPC int
	stackLen  int
	inCatch   bool
}

type completion struct {
	isThrow bool
	val     Value
}

type frame struct {
	closure  *Closure
	base     int
	ip       int
	handlers []handler
	pending  *completion
}

// VM is a stack bytecode virtual machine with a mark-and-sweep GC.
type VM struct {
	prog        *Program
	stack       []Value
	sp          int
	frames      []frame
	globals     []Value
	openUps     []*Upvalue
	objs        []gco
	gcThreshold int
	StressGC    bool
	Out         io.Writer
	gcs         int
	maxDepth    int
	finished    bool
	result      Value
}

// NewVM creates a VM for prog. When StressGC is true, every allocating
// operation triggers a garbage collection.
func NewVM(prog *Program) *VM {
	vm := &VM{
		prog:        prog,
		globals:     make([]Value, len(prog.Globals)),
		gcThreshold: 4096,
	}
	for i, name := range prog.Globals {
		if b, ok := builtins[name]; ok {
			vm.globals[i] = b
		}
	}
	return vm
}

// Run executes the program and returns its top-level return value.
func (vm *VM) Run() (Value, error) {
	vm.stack = vm.stack[:0]
	vm.frames = vm.frames[:0]
	vm.openUps = vm.openUps[:0]
	vm.sp = 0
	vm.finished = false
	vm.result = nil
	top := &Closure{Fn: vm.prog.Fn}
	vm.track(top)
	vm.push(top)
	vm.frames = append(vm.frames, frame{closure: top, base: 0})
	vm.maxDepth = 1
	for {
		if vm.finished {
			return vm.result, nil
		}
		if len(vm.frames) == 0 {
			return vm.result, nil
		}
		fr := &vm.frames[len(vm.frames)-1]
		code := fr.closure.Fn.Code
		if fr.ip < 0 || fr.ip >= len(code) {
			return nil, fmt.Errorf("runtime error: invalid instruction pointer %d", fr.ip)
		}
		ins := code[fr.ip]
		fr.ip++
		switch ins.Op {
		case OpConst:
			vm.push(vm.prog.Consts[ins.A])
		case OpNil:
			vm.push(nil)
		case OpTrue:
			vm.push(true)
		case OpFalse:
			vm.push(false)
		case OpPop:
			vm.pop()
		case OpDup:
			vm.push(vm.peek())
		case OpGetLocal:
			vm.push(vm.stack[fr.base+1+ins.A])
		case OpSetLocal:
			vm.stack[fr.base+1+ins.A] = vm.pop()
		case OpGetUpval:
			up := fr.closure.Upvalues[ins.A]
			if up.gcFreed() {
				return nil, fmt.Errorf("runtime error: use after free")
			}
			vm.push(vm.upvalGet(up))
		case OpSetUpval:
			up := fr.closure.Upvalues[ins.A]
			if up.gcFreed() {
				return nil, fmt.Errorf("runtime error: use after free")
			}
			vm.upvalSet(up, vm.pop())
		case OpGetGlobal:
			vm.push(vm.globals[ins.A])
		case OpSetGlobal:
			vm.globals[ins.A] = vm.pop()
		case OpCloseUpval:
			vm.closeUpvalues(fr.base + 1 + ins.A)
		case OpAdd:
			b := vm.pop()
			a := vm.pop()
			if as, ok := a.(string); ok {
				if bs, ok := b.(string); ok {
					vm.push(as + bs)
					continue
				}
			}
			af, aok := a.(float64)
			bf, bok := b.(float64)
			if !aok || !bok {
				return nil, fmt.Errorf("runtime error: unsupported operands for +")
			}
			vm.push(af + bf)
		case OpSub, OpMul, OpDiv, OpMod:
			b := vm.pop()
			a := vm.pop()
			af, aok := a.(float64)
			bf, bok := b.(float64)
			if !aok || !bok {
				return nil, fmt.Errorf("runtime error: unsupported operands for arithmetic")
			}
			switch ins.Op {
			case OpSub:
				vm.push(af - bf)
			case OpMul:
				vm.push(af * bf)
			case OpDiv:
				if bf == 0 {
					return nil, fmt.Errorf("runtime error: division by zero")
				}
				vm.push(af / bf)
			case OpMod:
				if bf == 0 {
					return nil, fmt.Errorf("runtime error: division by zero")
				}
				vm.push(math.Mod(af, bf))
			}
		case OpNeg:
			a := vm.pop()
			af, ok := a.(float64)
			if !ok {
				return nil, fmt.Errorf("runtime error: unary minus requires a number")
			}
			vm.push(-af)
		case OpNot:
			vm.push(!isTruthy(vm.pop()))
		case OpEq:
			b := vm.pop()
			a := vm.pop()
			vm.push(valuesEqual(a, b))
		case OpNeq:
			b := vm.pop()
			a := vm.pop()
			vm.push(!valuesEqual(a, b))
		case OpLt, OpLe, OpGt, OpGe:
			b := vm.pop()
			a := vm.pop()
			res, err := compareValues(ins.Op, a, b)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case OpJump:
			fr.ip = ins.A
		case OpJumpIfFalse:
			if !isTruthy(vm.pop()) {
				fr.ip = ins.A
			}
		case OpJumpIfTrue:
			if isTruthy(vm.pop()) {
				fr.ip = ins.A
			}
		case OpCall:
			argc := ins.A
			calleeIdx := vm.sp - argc - 1
			if calleeIdx < 0 {
				return nil, fmt.Errorf("runtime error: stack underflow")
			}
			callee := vm.stack[calleeIdx]
			switch c := callee.(type) {
			case *Builtin:
				res, err := c.Fn(vm, vm.stack[calleeIdx+1:vm.sp])
				if err != nil {
					return nil, err
				}
				vm.sp = calleeIdx
				vm.push(res)
			case *Closure:
				if c.gcFreed() {
					return nil, fmt.Errorf("runtime error: use after free")
				}
				if argc != c.Fn.Arity {
					return nil, fmt.Errorf("runtime error: %s expects %d arguments, got %d", funcName(c.Fn), c.Fn.Arity, argc)
				}
				vm.frames = append(vm.frames, frame{closure: c, base: calleeIdx})
				if len(vm.frames) > vm.maxDepth {
					vm.maxDepth = len(vm.frames)
				}
				if len(vm.frames) > maxCallFrames {
					return nil, fmt.Errorf("runtime error: max call depth %d exceeded", maxCallFrames)
				}
			default:
				return nil, fmt.Errorf("runtime error: value is not callable: %s", formatValue(callee))
			}
		case OpTailCall:
			argc := ins.A
			calleeIdx := vm.sp - argc - 1
			if calleeIdx < 0 {
				return nil, fmt.Errorf("runtime error: stack underflow")
			}
			callee := vm.stack[calleeIdx]
			switch c := callee.(type) {
			case *Builtin:
				res, err := c.Fn(vm, vm.stack[calleeIdx+1:vm.sp])
				if err != nil {
					return nil, err
				}
				vm.sp = calleeIdx
				if err := vm.doReturn(res); err != nil {
					return nil, err
				}
			case *Closure:
				if c.gcFreed() {
					return nil, fmt.Errorf("runtime error: use after free")
				}
				if argc != c.Fn.Arity {
					return nil, fmt.Errorf("runtime error: %s expects %d arguments, got %d", funcName(c.Fn), c.Fn.Arity, argc)
				}
				base := fr.base
				vm.closeUpvalues(base)
				for i := 0; i < argc; i++ {
					vm.stack[base+1+i] = vm.stack[calleeIdx+1+i]
				}
				vm.stack[base] = c
				vm.sp = base + 1 + argc
				fr.closure = c
				fr.ip = 0
				fr.handlers = fr.handlers[:0]
				fr.pending = nil
			default:
				return nil, fmt.Errorf("runtime error: value is not callable: %s", formatValue(callee))
			}
		case OpReturn:
			val := vm.pop()
			if err := vm.doReturn(val); err != nil {
				return nil, err
			}
		case OpNewArray:
			n := ins.A
			vm.maybeGC()
			items := make([]Value, n)
			for i := 0; i < n; i++ {
				items[i] = vm.stack[vm.sp-n+i]
			}
			vm.sp -= n
			arr := &Array{Items: items}
			vm.track(arr)
			vm.push(arr)
		case OpNewMap:
			vm.maybeGC()
			m := &Map{Items: map[string]Value{}}
			vm.track(m)
			vm.push(m)
		case OpClosure:
			fn := vm.prog.Consts[ins.A].(*Function)
			vm.maybeGC()
			cl := &Closure{Fn: fn}
			vm.track(cl)
			cl.Upvalues = make([]*Upvalue, len(fn.Upvals))
			for i, d := range fn.Upvals {
				if d.IsLocal {
					cl.Upvalues[i] = vm.captureUpvalue(fr.base + 1 + d.Index)
				} else {
					cl.Upvalues[i] = fr.closure.Upvalues[d.Index]
				}
			}
			vm.push(cl)
		case OpIndexGet:
			key := vm.pop()
			obj := vm.pop()
			res, err := vm.indexGet(obj, key)
			if err != nil {
				return nil, err
			}
			vm.push(res)
		case OpIndexSet:
			val := vm.pop()
			key := vm.pop()
			obj := vm.pop()
			if err := vm.indexSet(obj, key, val); err != nil {
				return nil, err
			}
		case OpTry:
			fr.handlers = append(fr.handlers, handler{
				catchPC:   ins.A,
				finallyPC: ins.B,
				stackLen:  vm.sp,
			})
		case OpPopTry:
			if len(fr.handlers) > 0 {
				fr.handlers = fr.handlers[:len(fr.handlers)-1]
			}
		case OpThrow:
			exc := vm.pop()
			if err := vm.doThrow(exc); err != nil {
				return nil, err
			}
		case OpFinallyDone:
			pending := fr.pending
			fr.pending = nil
			if pending == nil {
				continue
			}
			if pending.isThrow {
				if err := vm.doThrow(pending.val); err != nil {
					return nil, err
				}
			} else {
				if err := vm.doReturn(pending.val); err != nil {
					return nil, err
				}
			}
		default:
			return nil, fmt.Errorf("runtime error: unknown opcode %d", ins.Op)
		}
	}
}

func funcName(fn *Function) string {
	if fn.Name == "" {
		return "<fn>"
	}
	return fn.Name
}

func compareValues(op Opcode, a, b Value) (bool, error) {
	if as, ok := a.(string); ok {
		if bs, ok := b.(string); ok {
			switch op {
			case OpLt:
				return as < bs, nil
			case OpLe:
				return as <= bs, nil
			case OpGt:
				return as > bs, nil
			case OpGe:
				return as >= bs, nil
			}
		}
	}
	af, aok := a.(float64)
	bf, bok := b.(float64)
	if !aok || !bok {
		return false, fmt.Errorf("runtime error: comparison requires numbers or strings")
	}
	switch op {
	case OpLt:
		return af < bf, nil
	case OpLe:
		return af <= bf, nil
	case OpGt:
		return af > bf, nil
	case OpGe:
		return af >= bf, nil
	}
	return false, fmt.Errorf("runtime error: unknown comparison")
}

func (vm *VM) push(v Value) {
	if vm.sp < len(vm.stack) {
		vm.stack[vm.sp] = v
	} else {
		vm.stack = append(vm.stack, v)
	}
	vm.sp++
}

func (vm *VM) pop() Value {
	vm.sp--
	v := vm.stack[vm.sp]
	vm.stack[vm.sp] = nil
	return v
}

func (vm *VM) peek() Value {
	return vm.stack[vm.sp-1]
}

func (vm *VM) upvalGet(up *Upvalue) Value {
	if up.open {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			return vm.stack[up.slot]
		}
		return nil
	}
	return up.closed
}

func (vm *VM) upvalSet(up *Upvalue, v Value) {
	if up.open {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			vm.stack[up.slot] = v
		}
		return
	}
	up.closed = v
}

func (vm *VM) captureUpvalue(slot int) *Upvalue {
	for _, up := range vm.openUps {
		if up.slot == slot {
			return up
		}
	}
	up := &Upvalue{slot: slot, open: true}
	vm.track(up)
	idx := len(vm.openUps)
	for i, u := range vm.openUps {
		if u.slot > slot {
			idx = i
			break
		}
	}
	vm.openUps = append(vm.openUps, nil)
	copy(vm.openUps[idx+1:], vm.openUps[idx:])
	vm.openUps[idx] = up
	return up
}

func (vm *VM) closeUpvalues(threshold int) {
	if len(vm.openUps) == 0 {
		return
	}
	cut := len(vm.openUps)
	for i, up := range vm.openUps {
		if up.slot >= threshold {
			cut = i
			break
		}
	}
	if cut == len(vm.openUps) {
		return
	}
	for _, up := range vm.openUps[cut:] {
		if up.slot >= 0 && up.slot < vm.sp && up.slot < len(vm.stack) {
			up.closed = vm.stack[up.slot]
		} else {
			up.closed = nil
		}
		up.open = false
	}
	vm.openUps = vm.openUps[:cut]
}

func (vm *VM) doReturn(val Value) error {
	fi := len(vm.frames) - 1
	if fi < 0 {
		return fmt.Errorf("runtime error: return with no frame")
	}
	fr := &vm.frames[fi]
	fr.pending = nil
	for len(fr.handlers) > 0 {
		h := fr.handlers[len(fr.handlers)-1]
		fr.handlers = fr.handlers[:len(fr.handlers)-1]
		if h.finallyPC >= 0 {
			vm.closeUpvalues(h.stackLen)
			vm.sp = h.stackLen
			fr.pending = &completion{isThrow: false, val: val}
			fr.ip = h.finallyPC
			return nil
		}
	}
	base := fr.base
	vm.closeUpvalues(base)
	vm.sp = base
	vm.frames = vm.frames[:fi]
	vm.push(val)
	if len(vm.frames) == 0 {
		vm.result = val
		vm.finished = true
	}
	return nil
}

func (vm *VM) doThrow(exc Value) error {
	for {
		if len(vm.frames) == 0 {
			return fmt.Errorf("uncaught exception: %s", formatValue(exc))
		}
		fi := len(vm.frames) - 1
		fr := &vm.frames[fi]
		fr.pending = nil
		handled := false
		for len(fr.handlers) > 0 {
			hi := len(fr.handlers) - 1
			h := fr.handlers[hi]
			if h.catchPC >= 0 && !h.inCatch {
				fr.handlers[hi].inCatch = true
				vm.closeUpvalues(h.stackLen)
				vm.sp = h.stackLen
				vm.push(exc)
				fr.ip = h.catchPC
				handled = true
				break
			}
			fr.handlers = fr.handlers[:hi]
			if h.finallyPC >= 0 {
				vm.closeUpvalues(h.stackLen)
				vm.sp = h.stackLen
				fr.pending = &completion{isThrow: true, val: exc}
				fr.ip = h.finallyPC
				handled = true
				break
			}
		}
		if handled {
			return nil
		}
		base := fr.base
		vm.closeUpvalues(base)
		vm.sp = base
		vm.frames = vm.frames[:fi]
		if len(vm.frames) == 0 {
			return fmt.Errorf("uncaught exception: %s", formatValue(exc))
		}
	}
}

func (vm *VM) indexGet(obj, key Value) (Value, error) {
	switch o := obj.(type) {
	case *Array:
		if o.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		kf, ok := key.(float64)
		if !ok {
			return nil, fmt.Errorf("runtime error: array index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 || idx >= len(o.Items) {
			return nil, nil
		}
		return o.Items[idx], nil
	case *Map:
		if o.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		ks, ok := key.(string)
		if !ok {
			return nil, fmt.Errorf("runtime error: map key must be a string")
		}
		return o.Items[ks], nil
	case string:
		ks, ok := key.(string)
		if ok {
			return nil, fmt.Errorf("runtime error: string index must be a number, got string %q", ks)
		}
		kf, ok := key.(float64)
		if !ok {
			return nil, fmt.Errorf("runtime error: string index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 || idx >= len(o) {
			return nil, nil
		}
		return string(o[idx]), nil
	}
	return nil, fmt.Errorf("runtime error: cannot index value of type %s", formatValue(obj))
}

func (vm *VM) indexSet(obj, key, val Value) error {
	switch o := obj.(type) {
	case *Array:
		if o.gcFreed() {
			return fmt.Errorf("runtime error: use after free")
		}
		kf, ok := key.(float64)
		if !ok {
			return fmt.Errorf("runtime error: array index must be a number")
		}
		idx := int(kf)
		if float64(idx) != kf || idx < 0 {
			return fmt.Errorf("runtime error: invalid array index")
		}
		for len(o.Items) <= idx {
			o.Items = append(o.Items, nil)
		}
		o.Items[idx] = val
		return nil
	case *Map:
		if o.gcFreed() {
			return fmt.Errorf("runtime error: use after free")
		}
		ks, ok := key.(string)
		if !ok {
			return fmt.Errorf("runtime error: map key must be a string")
		}
		o.Items[ks] = val
		return nil
	}
	return fmt.Errorf("runtime error: cannot assign index on value of type %s", formatValue(obj))
}

func (vm *VM) track(o gco) {
	vm.objs = append(vm.objs, o)
}

// ObjectCount returns the number of live tracked heap objects.
func (vm *VM) ObjectCount() int { return len(vm.objs) }

// GCs returns the number of collections performed.
func (vm *VM) GCs() int { return vm.gcs }

// MaxCallDepth returns the maximum simultaneous call frame depth reached.
func (vm *VM) MaxCallDepth() int { return vm.maxDepth }

func (vm *VM) maybeGC() {
	if vm.StressGC || len(vm.objs) >= vm.gcThreshold {
		vm.Collect()
	}
}

func (vm *VM) markValue(v Value, queue *[]gco) {
	switch x := v.(type) {
	case *Closure:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Upvalue:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Array:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	case *Map:
		if x.marked {
			return
		}
		x.marked = true
		*queue = append(*queue, x)
	}
}

// Collect runs a full mark-and-sweep garbage collection and returns the
// number of surviving objects.
func (vm *VM) Collect() int {
	vm.gcs++
	queue := make([]gco, 0, len(vm.objs))
	for i := 0; i < vm.sp && i < len(vm.stack); i++ {
		vm.markValue(vm.stack[i], &queue)
	}
	for _, g := range vm.globals {
		vm.markValue(g, &queue)
	}
	for _, up := range vm.openUps {
		vm.markValue(up, &queue)
	}
	for i := range vm.frames {
		fr := &vm.frames[i]
		vm.markValue(fr.closure, &queue)
		if fr.pending != nil {
			vm.markValue(fr.pending.val, &queue)
		}
	}
	for qi := 0; qi < len(queue); qi++ {
		switch o := queue[qi].(type) {
		case *Closure:
			for _, up := range o.Upvalues {
				vm.markValue(up, &queue)
			}
		case *Upvalue:
			if o.open {
				if o.slot >= 0 && o.slot < vm.sp && o.slot < len(vm.stack) {
					vm.markValue(vm.stack[o.slot], &queue)
				}
			} else {
				vm.markValue(o.closed, &queue)
			}
		case *Array:
			for _, it := range o.Items {
				vm.markValue(it, &queue)
			}
		case *Map:
			for _, it := range o.Items {
				vm.markValue(it, &queue)
			}
		}
	}
	keep := vm.objs[:0]
	for _, o := range vm.objs {
		if o.gcMarked() {
			o.gcSetMarked(false)
			keep = append(keep, o)
		} else {
			o.gcSetFreed(true)
		}
	}
	vm.objs = keep
	vm.gcThreshold = len(vm.objs) * 2
	if vm.gcThreshold < 4096 {
		vm.gcThreshold = 4096
	}
	return len(vm.objs)
}

var builtins = map[string]*Builtin{
	"print":       {Name: "print", Fn: builtinPrint},
	"len":         {Name: "len", Fn: builtinLen},
	"push":        {Name: "push", Fn: builtinPush},
	"newmap":      {Name: "newmap", Fn: builtinNewMap},
	"newarray":    {Name: "newarray", Fn: builtinNewArray},
	"str":         {Name: "str", Fn: builtinStr},
	"gc":          {Name: "gc", Fn: builtinGC},
	"liveObjects": {Name: "liveObjects", Fn: builtinLiveObjects},
}

func builtinPrint(vm *VM, args []Value) (Value, error) {
	var b strings.Builder
	for i, a := range args {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(formatValue(a))
	}
	b.WriteByte('\n')
	if vm.Out != nil {
		io.WriteString(vm.Out, b.String())
	}
	return nil, nil
}

func builtinLen(vm *VM, args []Value) (Value, error) {
	if len(args) != 1 {
		return nil, fmt.Errorf("runtime error: len expects 1 argument")
	}
	switch x := args[0].(type) {
	case *Array:
		if x.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		return float64(len(x.Items)), nil
	case *Map:
		if x.gcFreed() {
			return nil, fmt.Errorf("runtime error: use after free")
		}
		return float64(len(x.Items)), nil
	case string:
		return float64(len(x)), nil
	}
	return nil, fmt.Errorf("runtime error: len requires an array, map or string")
}

func builtinPush(vm *VM, args []Value) (Value, error) {
	if len(args) < 2 {
		return nil, fmt.Errorf("runtime error: push expects an array and at least one value")
	}
	arr, ok := args[0].(*Array)
	if !ok {
		return nil, fmt.Errorf("runtime error: push requires an array")
	}
	if arr.gcFreed() {
		return nil, fmt.Errorf("runtime error: use after free")
	}
	arr.Items = append(arr.Items, args[1:]...)
	return arr, nil
}

func builtinNewMap(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: newmap expects 0 arguments")
	}
	vm.maybeGC()
	m := &Map{Items: map[string]Value{}}
	vm.track(m)
	return m, nil
}

func builtinNewArray(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: newarray expects 0 arguments")
	}
	vm.maybeGC()
	a := &Array{Items: []Value{}}
	vm.track(a)
	return a, nil
}

func builtinStr(vm *VM, args []Value) (Value, error) {
	if len(args) != 1 {
		return nil, fmt.Errorf("runtime error: str expects 1 argument")
	}
	return formatValue(args[0]), nil
}

func builtinGC(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: gc expects 0 arguments")
	}
	return float64(vm.Collect()), nil
}

func builtinLiveObjects(vm *VM, args []Value) (Value, error) {
	if len(args) != 0 {
		return nil, fmt.Errorf("runtime error: liveObjects expects 0 arguments")
	}
	return float64(vm.ObjectCount()), nil
}
''',
}


_T3_HIDDEN = r'''package minivm_test

import (
	"bytes"
	"fmt"
	"strings"
	"sync"
	"testing"

	"minivm"
)

func compileAndRun(t *testing.T, src string, stress bool, out *bytes.Buffer) (minivm.Value, *minivm.VM) {
	t.Helper()
	prog, err := minivm.Compile(src)
	if err != nil {
		t.Fatalf("compile failed: %v\nsrc:\n%s", err, src)
	}
	vm := minivm.NewVM(prog)
	vm.StressGC = stress
	if out != nil {
		vm.Out = out
	}
	v, err := vm.Run()
	if err != nil {
		t.Fatalf("run failed: %v", err)
	}
	return v, vm
}

func TestHidden_language_core(t *testing.T) {
	var out bytes.Buffer
	v, _ := compileAndRun(t, `
fn fib(n) { if (n < 2) { return n; } return fib(n - 1) + fib(n - 2); }
let total = 0;
let i = 1;
while (i <= 5) { total = total + i; i = i + 1; }
let a = [1, 2];
let n = push(a, 3);
let m = newmap();
m["k"] = "v";
let flag = 0;
if (total == 15 && len(a) == 3 && n == a && m["k"] == "v" && (flag || 1 == 1)) {
  total = total + fib(7);
} else {
  total = -1;
}
print("sum", total, str(a));
return total;
`, false, &out)
	if v != float64(28) {
		t.Fatalf("expected 28 got %v", v)
	}
	if strings.TrimSpace(out.String()) != "sum 28 [1, 2, 3]" {
		t.Fatalf("unexpected output %q", out.String())
	}
	// Short-circuit must not evaluate the right operand when unnecessary.
	v2, _ := compileAndRun(t, `
fn boom() { throw "should not run"; }
let r1 = false && boom();
let r2 = true || boom();
let r3 = 0;
if (r1 == false && r2 == true) { r3 = 1; }
return [r1, r2, r3];
`, false, nil)
	arr, ok := v2.(*minivm.Array)
	if !ok || len(arr.Items) != 3 {
		t.Fatalf("expected array, got %v", v2)
	}
	if arr.Items[0] != false || arr.Items[1] != true || arr.Items[2] != float64(1) {
		t.Fatalf("short-circuit failed: %v", arr.Items)
	}
}

func TestHidden_shared_upvalues(t *testing.T) {
	v, _ := compileAndRun(t, `
fn makePair() {
  let n = 0;
  let inc = fn(d) { n = n + d; return n; };
  let get = fn() { return n; };
  return [inc, get];
}
let p = makePair();

fn outer() {
  let x = 1;
  let mid = fn() {
    let y = 10;
    let get = fn() { return x + y; };
    let bump = fn() { x = x + 1; y = y + 1; };
    return [get, bump];
  };
  let q = mid();
  x = 5;
  let first = q[0]();
  q[1]();
  return [first, q[0]()];
}

let fact = fn(n) { if (n <= 1) { return 1; } return n * fact(n - 1); };
return [p[0](5), p[0](2), p[1](), p[0](1), outer(), fact(6)];
`, false, nil)
	want := []minivm.Value{float64(5), float64(7), float64(7), float64(8),
		[]float64{15, 17}, float64(720)}
	_ = want
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 6 {
		t.Fatalf("expected array of 6, got %v", v)
	}
	wantSimple := []minivm.Value{float64(5), float64(7), float64(7), float64(8), nil, float64(720)}
	inner, ok := arr.Items[4].(*minivm.Array)
	if !ok || len(inner.Items) != 2 {
		t.Fatalf("expected inner array, got %v", arr.Items[4])
	}
	if inner.Items[0] != float64(15) || inner.Items[1] != float64(17) {
		t.Fatalf("nested upvalue chain: expected [15 17], got %v", inner.Items)
	}
	for i, w := range wantSimple {
		if w != nil && arr.Items[i] != w {
			t.Fatalf("item %d: expected %v got %v", i, w, arr.Items[i])
		}
	}
}

func TestHidden_loop_closure_capture(t *testing.T) {
	v, _ := compileAndRun(t, `
let fns = [];
let i = 0;
while (i < 3) {
  let j = i * 10;
  fns = push(fns, fn() { return j; });
  i = i + 1;
}
let shared = [];
i = 0;
while (i < 3) {
  shared = push(shared, fn() { return i; });
  i = i + 1;
}
let out = [];
let out2 = [];
let k = 0;
while (k < 3) {
  out = push(out, fns[k]());
  out2 = push(out2, shared[k]());
  k = k + 1;
}
// Nested block shadowing: inner binding must close on block exit.
let box = [];
let x = 1;
box = push(box, fn() { return x; });
{
  let x = 50;
  box = push(box, fn() { x = x + 1; return x; });
  x = 60;
}
x = 7;
return [out, out2, box[0](), box[1](), box[0]()];
`, false, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 5 {
		t.Fatalf("expected 5 results, got %v", v)
	}
	out, ok1 := arr.Items[0].(*minivm.Array)
	out2, ok2 := arr.Items[1].(*minivm.Array)
	if !ok1 || !ok2 || len(out.Items) != 3 || len(out2.Items) != 3 {
		t.Fatalf("bad arrays: %v", arr.Items)
	}
	for i := 0; i < 3; i++ {
		if out.Items[i] != float64(i*10) {
			t.Fatalf("loop body local capture: item %d expected %d got %v", i, i*10, out.Items[i])
		}
		if out2.Items[i] != float64(3) {
			t.Fatalf("shared loop counter capture: item %d expected 3 got %v", i, out2.Items[i])
		}
	}
	if arr.Items[2] != float64(7) {
		t.Fatalf("outer x expected 7 got %v", arr.Items[2])
	}
	if arr.Items[3] != float64(61) {
		t.Fatalf("inner x closure expected 61 got %v", arr.Items[3])
	}
	if arr.Items[4] != float64(7) {
		t.Fatalf("outer x after inner increments expected 7 got %v", arr.Items[4])
	}
}

func TestHidden_tco_mutual_recursion(t *testing.T) {
	v, vm := compileAndRun(t, `
fn isEven(n) { if (n == 0) { return true; } return isOdd(n - 1); }
fn isOdd(n) { if (n == 0) { return false; } return isEven(n - 1); }
fn countdown(n, acc) {
  if (n == 0) { return acc; }
  let k = n;
  return countdown(n - 1, acc + k);
}
fn build(n) {
  if (n == 0) { return fn() { return n; }; }
  let local = n;
  let unused = fn() { return local; };
  return build(n - 1);
}
let c = build(50000);
return [isEven(200000), isOdd(199999), isEven(199999), isOdd(200000), countdown(20000, 0), c()];
`, false, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 6 {
		t.Fatalf("expected 6 results, got %v", v)
	}
	want := []minivm.Value{true, true, false, false, float64(20000 * 20001 / 2), float64(0)}
	for i, w := range want {
		if arr.Items[i] != w {
			t.Fatalf("item %d: expected %v got %v", i, w, arr.Items[i])
		}
	}
	if vm.MaxCallDepth() > 4 {
		t.Fatalf("tail calls must reuse frames; max call depth was %d", vm.MaxCallDepth())
	}
}

func TestHidden_try_catch_finally_basics(t *testing.T) {
	v, _ := compileAndRun(t, `
let out = "";
fn run() {
  try {
    out = out + "A";
    throw "boom";
    out = out + "X";
  } catch (e) {
    out = out + "B" + e;
    return out;
  } finally {
    out = out + "F";
  }
}
let r = run();
let out2 = "";
try { out2 = out2 + "1"; } finally { out2 = out2 + "2"; }
let log = "";
fn nested() {
  try {
    try { throw "inner"; } catch (e) { log = log + "c" + e; throw "outer"; } finally { log = log + "f1"; }
  } catch (e2) { log = log + "C" + e2; }
  return log;
}
let n = nested();
let uncaught = "";
try { throw 42; } catch (e) { uncaught = "v" + str(e); }
return [r, out, out2, n, uncaught];
`, false, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 5 {
		t.Fatalf("expected 5 results, got %v", v)
	}
	want := []minivm.Value{"ABboom", "ABboomF", "12", "cinnerf1Couter", "v42"}
	for i, w := range want {
		if arr.Items[i] != w {
			t.Fatalf("item %d: expected %q got %q", i, w, arr.Items[i])
		}
	}
}

func TestHidden_nested_finally_semantics(t *testing.T) {
	v, _ := compileAndRun(t, `
let log = "";
fn f1() {
  try {
    try { log = log + "a"; return 7; }
    finally { log = log + "b"; }
  } finally { log = log + "c"; }
}
let r1 = f1();
fn f2() { try { return 1; } finally { return 2; } }
let r2 = f2();
fn f3() { try { return 3; } finally { throw "fin"; } }
let r3 = "none";
try { f3(); } catch (e) { r3 = "caught:" + e; }
fn f4() {
  let v = 1;
  let get = nil;
  try {
    get = fn() { return v; };
    v = 99;
    throw "boom";
  } catch (e) {
    return log + "|" + e + "|" + str(get());
  } finally {
    log = log + "F";
  }
}
let r4 = f4();
fn f5() {
  let order = "";
  try {
    try { order = order + "1"; throw "x"; }
    finally { order = order + "2"; throw "y"; }
  } catch (e) { order = order + "3" + e; }
  return order;
}
let r5 = f5();
return [r1, log, r2, r3, r4, r5];
`, false, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 6 {
		t.Fatalf("expected 6 results, got %v", v)
	}
	want := []minivm.Value{float64(7), "abcF", float64(2), "caught:fin", "abc|boom|99", "123y"}
	for i, w := range want {
		if arr.Items[i] != w {
			t.Fatalf("item %d: expected %v got %v", i, w, arr.Items[i])
		}
	}
}

func TestHidden_gc_reachable_survival(t *testing.T) {
	v, vm := compileAndRun(t, `
fn makeAdder(base) {
  let box = [base, base + 1];
  return fn(n) { box[0] = box[0] + n; return box[0] + box[1]; };
}
let f = makeAdder(10);
let before = gc();
let a = f(5);
let h = fn() {
  try {
    let arr = [1, 2, 3];
    return arr;
  } finally {
    gc();
  }
};
let r = h();
let counters = [];
let i = 0;
while (i < 50) {
  let k = i;
  counters = push(counters, fn() { k = k + 1; return k; });
  i = i + 1;
}
let sum = 0;
let j = 0;
while (j < 50) {
  sum = sum + counters[j]();
  sum = sum + counters[j]();
  j = j + 1;
}
let live0 = gc();
let t = 0;
while (t < 200) { let tmp = [t, t]; t = t + 1; }
let live = liveObjects();
return [a, len(r), r[0] + r[1] + r[2], sum, before >= 1, live < 200, live0 < 400];
`, true, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 7 {
		t.Fatalf("expected 7 results, got %v", v)
	}
	want := []minivm.Value{float64(26), float64(3), float64(6), float64(2600), true, true, true}
	for i, w := range want {
		if arr.Items[i] != w {
			t.Fatalf("item %d: expected %v got %v", i, w, arr.Items[i])
		}
	}
	if vm.GCs() < 100 {
		t.Fatalf("StressGC must collect automatically; GCs=%d", vm.GCs())
	}
}

func TestHidden_gc_cycle_collection(t *testing.T) {
	v, vm := compileAndRun(t, `
let base = gc();
let i = 0;
while (i < 2000) {
  let a = newmap();
  let b = newmap();
  a["peer"] = b;
  b["peer"] = a;
  a["self"] = a;
  let arr = [a, b];
  arr[0] = b;
  i = i + 1;
}
let after = gc();
let live = liveObjects();
return [base, after, live];
`, true, nil)
	arr, ok := v.(*minivm.Array)
	if !ok || len(arr.Items) != 3 {
		t.Fatalf("expected 3 results, got %v", v)
	}
	base := arr.Items[0].(float64)
	after := arr.Items[1].(float64)
	if after > base+20 {
		t.Fatalf("unreachable cycles leaked: base=%v after=%v", base, after)
	}
	if vm.GCs() < 1500 {
		t.Fatalf("StressGC must collect on allocation; GCs=%d", vm.GCs())
	}
}

func TestHidden_race_concurrent_vms(t *testing.T) {
	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			src := fmt.Sprintf(`
fn make() {
  let n = %d;
  let inc = fn() { n = n + 1; return n; };
  let get = fn() { return n; };
  return [inc, get];
}
let p = make();
let i = 0;
while (i < 5) { p[0](); i = i + 1; }
let log = "";
try {
  return [p[1](), len([1, 2, 3])];
} finally {
  let tmp = newmap();
  tmp["x"] = log;
  log = log + "f";
}
`, id)
			prog, err := minivm.Compile(src)
			if err != nil {
				errs <- fmt.Errorf("worker %d compile: %w", id, err)
				return
			}
			vm := minivm.NewVM(prog)
			vm.StressGC = true
			v, err := vm.Run()
			if err != nil {
				errs <- fmt.Errorf("worker %d run: %w", id, err)
				return
			}
			arr, ok := v.(*minivm.Array)
			if !ok || len(arr.Items) != 2 {
				errs <- fmt.Errorf("worker %d bad result %v", id, v)
				return
			}
			if arr.Items[0] != float64(id+5) || arr.Items[1] != float64(3) {
				errs <- fmt.Errorf("worker %d got %v want [%d 3]", id, arr.Items, id+5)
				return
			}
		}(w)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}
'''


_T3_CHECKS: list[tuple[str, float | None]] = [
    ("language_core", 2.0),
    ("shared_upvalues", 3.0),
    ("loop_closure_capture", 2.0),
    ("tco_mutual_recursion", 3.0),
    ("try_catch_finally_basics", 2.0),
    ("nested_finally_semantics", 3.0),
    ("gc_reachable_survival", 2.0),
    ("gc_cycle_collection", 2.0),
    ("race_concurrent_vms", 1.0),
]


def _grade_t3(workdir: Path) -> list[CheckResult]:
    return grade_with_hidden_go(workdir, _T3_HIDDEN, _T3_CHECKS, timeout=90.0, race=True)



_T4_STARTER: dict[str, str] = {
    'ISSUE.md': r'''# lsmkv — LSM-Tree Storage Engine with Snapshots, Leveled Compaction, and Crash Recovery

`lsmkv` is a persistent ordered key-value storage engine (Go standard library only, module
`lsmkv`). It keeps all versions of keys with monotonic sequence numbers, flushes memtables
to SSTables, compacts L0 into non-overlapping leveled tables, supports snapshot-isolated
reads and range scans, and recovers from disk on `Open`. Several subsystems in the starter
are broken or incomplete and interact with each other. Fix the engine so the full contract
below holds while keeping the exported API stable.

## Public API (must remain compatible)

- `Open(opts Options) (*DB, error)`, `(*DB).Close() error`, `(*DB).Put(key, value []byte) error`,
  `(*DB).Delete(key []byte) error`, `(*DB).Get(key []byte) ([]byte, bool, error)`
- `(*DB).Flush() error` — writes the active memtable to an L0 SSTable
- `(*DB).Compact() error` — one leveled compaction round: L0 into L1, and L1 into L2 when
  L1 exceeds `Options.Level1MaxBytes`
- `(*DB).CompactAll() error` — compacts all data down to the bottom level (L2)
- `(*DB).Snapshot() *Snapshot`; `(*Snapshot).Get`, `(*Snapshot).NewIterator`,
  `(*Snapshot).Close`
- `(*DB).NewIterator() Iterator`; `Iterator` has `Seek`, `Next`, `Valid`, `Key`, `Value`
- `(*DB).Stats() Stats`, `(*DB).TableInfos() []TableInfo`
- `NewBloomFilter(bitsPerKey int, keys [][]byte) *BloomFilter`,
  `(*BloomFilter).MayContain`, `(*BloomFilter).Encode`, `DecodeBloomFilter`

Keys and values are arbitrary byte slices. All `Get`/scan results must reflect the exact
logical state at the read sequence (latest for `DB.Get`, snapshot sequence for `Snapshot`).
All operations except iterator consumption must be safe for concurrent use.

## 1. Sequence numbers and snapshot isolation

Every `Put`/`Delete` receives the next monotonically increasing `seq` (`LastSeq` in
`Stats`). Deletes are stored as tombstones (not simply dropped) with their own sequence
number. A `Snapshot` captures the current `LastSeq`; its `Get` and iterators must see
exactly the writes with `seq <= snapshotSeq` even while newer writes, flushes, and
compactions happen. Multiple snapshots may be live at once, including a snapshot taken
before a flush and iterated after several full compactions.

Compaction must preserve every version still needed by any live snapshot and must not
lose or resurrect data. A tombstone must only be discarded when no lower level can hold
older data that it shadows and no live snapshot requires older versions; otherwise a
deleted key reappears from deeper levels ("tombstone resurrection"). Long-lived snapshots
must still read their historical value after `CompactAll`.

Sequence numbers must be written into SSTable entries and preserved through flush and
compaction; dropping them (for example writing seq 0) breaks snapshot isolation and version
ordering. `Delete` must shadow older values in every level, including after reopening.

## 2. Leveled compaction and Bloom filters

Levels are: L0 (possibly overlapping SSTables, newest first), L1 and L2 (non-overlapping,
sorted by key range). `Compact` moves all L0 tables into L1 (merging with L1) and moves L1
into L2 when total L1 bytes exceed `Level1MaxBytes`. `CompactAll` pushes all data to L2.
Tables at L1/L2 must have disjoint key ranges and their versions of a key must not be
split across different tables. Output size is guided by `TargetFileBytes`, block size by
`BlockSize`.

The manifest (`MANIFEST`) records the level layout and must be updated **atomically**
(write temp file, fsync, rename). New output tables must be fully written before the
manifest switches to them; old input tables are deleted only after the manifest update
succeeds. `Open` must ignore and clean up leftover `*.tmp` files and ignore orphan
`*.sst` files that the manifest does not reference. All files listed in the manifest must
exist after a successful compaction and reopen.

Bloom filters: `NewBloomFilter(bitsPerKey, keys)` must build a filter with no false
negatives and, at 10 bits per key, a false-positive rate below 3% for random absent keys
(use `k ≈ bitsPerKey * ln 2` independent hash probes per key). `Encode`/`DecodeBloomFilter`
must round-trip the filter. Each SSTable carries a Bloom filter over its keys and uses it
on point lookups.

## 3. Merging range iterator

`DB.NewIterator()` and `Snapshot.NewIterator()` return an iterator over the visible state
at creation time: all sources (active memtable and every level), newest visible version per
key, older versions deduplicated, and tombstones omitted. Keys are yielded in strictly
increasing byte order. `Seek(key)` positions at the first key `>= key` (`nil` seeks to the
first key); `Valid()` is false when exhausted or nothing matches; `Next()` advances;
`Key()`/`Value()` are valid only while `Valid()`.

## 4. Crash recovery and integrity

WAL (`wal.log`): records are `[u32 payloadLen][u32 crc32(payload)][payload]` where payload
is the encoded entry (`kind`, `seq`, `key`, `value`). `Put`/`Delete` append a record and
apply it to the memtable. On `Open`, replay every valid WAL record into the memtable; if
the tail contains a truncated record, a bad CRC, or malformed entry bytes (for example
from a crash mid-write), stop replay at the last valid record, truncate the WAL to that
offset, and continue opening successfully. Earlier committed records must never be lost,
and new writes after recovery must persist across another reopen. Flushing a memtable
truncates/resets the WAL only after the SSTable and manifest are safely persisted.

SSTable format: entries are stored uncompressed (keys and values verbatim) in data blocks,
each wrapped with a length prefix and a CRC32 checksum; the file has a header magic, a
Bloom block, an index block, and a fixed footer with checksums. `Open` must parse and
verify the footer, index, bloom, and every data block checksum of each table referenced by
the manifest, and return an error if any table is corrupt (missing, truncated, bad magic,
or checksum mismatch). Reads must never silently return corrupted data.

## Files

`wal.go`, `memtable.go`, `bloom.go`, `sstable.go`, `compaction.go`, `iterator.go`, `db.go`,
`smoke_test.go`. Keep the public API stable. `go test ./...` and `go test -race ./...`
must pass; the hidden grader runs a randomized model checker, snapshot and tombstone
traps, leveled-layout checks, Bloom false-positive measurement, WAL/SSTable corruption
recovery, and concurrent race tests.
''',
    'bloom.go': r'''package lsmkv

import (
	"encoding/binary"
	"errors"
	"hash/fnv"
	"math"
)

// BloomFilter is a classic Bloom filter using double hashing.
type BloomFilter struct {
	bits []byte
	m    uint32
	k    uint32
}

func bloomHashes(key []byte) (uint64, uint64) {
	h := fnv.New64a()
	h.Write(key)
	h1 := h.Sum64()

	h2h := fnv.New64()
	h2h.Write([]byte{0x9e, 0x37, 0x79, 0x9b})
	h2h.Write(key)
	h2 := h2h.Sum64()
	if h2 == 0 {
		h2 = 0x9e3779b97f4a7c15
	}
	if h2%2 == 0 {
		h2++
	}
	return h1, h2
}

// NewBloomFilter builds a bloom filter for keys with the given bits per key.
func NewBloomFilter(bitsPerKey int, keys [][]byte) *BloomFilter {
	if bitsPerKey < 1 {
		bitsPerKey = 10
	}
	k := uint32(math.Round(float64(bitsPerKey) * math.Ln2))
	if k < 1 {
		k = 1
	}
	mBits := len(keys) * bitsPerKey
	if mBits < 64 {
		mBits = 64
	}
	mBits = (mBits + 7) / 8 * 8
	b := &BloomFilter{bits: make([]byte, mBits/8), m: uint32(mBits), k: k}
	for _, key := range keys {
		b.add(key)
	}
	return b
}

func (b *BloomFilter) add(key []byte) {
	h1, _ := bloomHashes(key)
	for i := uint32(0); i < b.k; i++ {
		pos := h1 % uint64(b.m)
		b.bits[pos/8] |= 1 << (pos % 8)
	}
}

// MayContain reports whether key may be in the set (no false negatives).
func (b *BloomFilter) MayContain(key []byte) bool {
	if b == nil || b.m == 0 || len(b.bits) == 0 {
		return false
	}
	h1, _ := bloomHashes(key)
	for i := uint32(0); i < b.k; i++ {
		pos := h1 % uint64(b.m)
		if b.bits[pos/8]&(1<<(pos%8)) == 0 {
			return false
		}
	}
	return true
}

// Encode serializes the filter: [u32 mBits][u32 k][bits...].
func (b *BloomFilter) Encode() []byte {
	out := make([]byte, 8+len(b.bits))
	binary.LittleEndian.PutUint32(out[0:4], b.m)
	binary.LittleEndian.PutUint32(out[4:8], b.k)
	copy(out[8:], b.bits)
	return out
}

// DecodeBloomFilter parses an encoded bloom filter.
func DecodeBloomFilter(data []byte) (*BloomFilter, error) {
	if len(data) < 8 {
		return nil, errors.New("lsmkv: bloom filter too short")
	}
	m := binary.LittleEndian.Uint32(data[0:4])
	k := binary.LittleEndian.Uint32(data[4:8])
	if m == 0 || k == 0 || uint64(len(data)-8) != uint64((m+7)/8) {
		return nil, errors.New("lsmkv: malformed bloom filter")
	}
	bits := make([]byte, len(data)-8)
	copy(bits, data[8:])
	return &BloomFilter{bits: bits, m: m, k: k}, nil
}
''',
    'compaction.go': r'''package lsmkv

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// compactLevelsLocked merges all tables of level `from` and `to` into fresh
// tables at level `to`.
func (db *DB) compactLevelsLocked(from, to int) error {
	if len(db.levels[from]) == 0 && len(db.levels[to]) == 0 {
		return nil
	}
	inputs := make([]*sstable, 0, len(db.levels[from])+len(db.levels[to]))
	inputs = append(inputs, db.levels[from]...)
	inputs = append(inputs, db.levels[to]...)

	seen := make(map[string]entry)
	for _, t := range inputs {
		es, err := t.allEntries()
		if err != nil {
			return err
		}
		for _, e := range es {
			k := string(e.key)
			if cur, ok := seen[k]; !ok || e.seq >= cur.seq {
				seen[k] = e
			}
		}
	}
	keys := make([]string, 0, len(seen))
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	outEntries := make([]entry, 0, len(keys))
	for _, k := range keys {
		e := seen[k]
		if e.kind == kindDelete {
			continue
		}
		outEntries = append(outEntries, entry{key: e.key, val: e.val, seq: 0, kind: kindPut})
	}

	var newTables []*sstable
	var newMetas []tableMeta
	flushChunk := func(chunk []entry) error {
		if len(chunk) == 0 {
			return nil
		}
		id := db.nextFileID
		db.nextFileID++
		file := fmt.Sprintf("%06d.sst", id)
		path := filepath.Join(db.dir, file)
		tbl, err := writeSSTable(path, chunk, db.opts.BlockSize, db.opts.BloomBitsPerKey)
		if err != nil {
			return err
		}
		newTables = append(newTables, tbl)
		newMetas = append(newMetas, tableMeta{
			ID:      id,
			File:    file,
			MinKey:  append([]byte(nil), tbl.minKey...),
			MaxKey:  append([]byte(nil), tbl.maxKey...),
			Size:    tbl.size,
			Entries: tbl.entries,
		})
		return nil
	}
	target := db.opts.TargetFileBytes
	if target < 256 {
		target = 256
	}
	var cur []entry
	curSize := 0
	curKey := ""
	for _, e := range outEntries {
		k := string(e.key)
		sz := e.approxSize()
		if len(cur) > 0 && curKey != k && curSize+sz > target {
			if err := flushChunk(cur); err != nil {
				return err
			}
			cur = nil
			curSize = 0
		}
		cur = append(cur, e)
		curSize += sz
		curKey = k
	}
	if err := flushChunk(cur); err != nil {
		return err
	}
	db.levels[from] = nil
	db.levels[to] = newTables
	db.metas[from] = nil
	db.metas[to] = newMetas
	for _, t := range inputs {
		os.Remove(t.path)
	}
	return nil
}
''',
    'db.go': r'''package lsmkv

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

const numLevels = 3 // L0 (overlapping), L1, L2 (bottom, non-overlapping)

// ErrClosed is returned when operating on a closed DB or Snapshot.
var ErrClosed = errors.New("lsmkv: database is closed")

// Options configures a DB.
type Options struct {
	Dir             string
	MemTableBytes   int   // auto-flush threshold; 0 disables auto-flush
	Level1MaxBytes  int64 // compact L1 into L2 above this size
	TargetFileBytes int   // maximum approximate bytes per compacted table
	BlockSize       int   // approximate bytes per SSTable block
	BloomBitsPerKey int   // bloom filter bits per key
}

func (o *Options) setDefaults() {
	if o.MemTableBytes == 0 {
		o.MemTableBytes = 1 << 20
	}
	if o.Level1MaxBytes <= 0 {
		o.Level1MaxBytes = 64 << 10
	}
	if o.TargetFileBytes <= 0 {
		o.TargetFileBytes = 8 << 10
	}
	if o.BlockSize <= 0 {
		o.BlockSize = 512
	}
	if o.BloomBitsPerKey <= 0 {
		o.BloomBitsPerKey = 10
	}
}

type tableMeta struct {
	ID      uint64
	File    string
	MinKey  []byte
	MaxKey  []byte
	Size    int64
	Entries int
}

type manifest struct {
	LastSeq    uint64
	NextFileID uint64
	Levels     [][]tableMeta
}

// TableInfo describes one live SSTable.
type TableInfo struct {
	Level   int
	File    string
	MinKey  []byte
	MaxKey  []byte
	Size    int64
	Entries int
}

// Stats summarizes current DB state.
type Stats struct {
	LevelTables     []int
	LevelBytes      []int64
	MemTableEntries int
	LastSeq         uint64
}

// DB is an LSM-tree key-value store with snapshot isolation.
type DB struct {
	mu         sync.Mutex
	opts       Options
	dir        string
	wal        *os.File
	active     *memTable
	levels     [][]*sstable
	metas      [][]tableMeta
	lastSeq    uint64
	nextFileID uint64
	snapshots  map[*Snapshot]struct{}
	closed     bool
}

// Open opens or creates a database in opts.Dir, recovering the manifest,
// SSTables and WAL.
func Open(opts Options) (*DB, error) {
	opts.setDefaults()
	if opts.Dir == "" {
		return nil, errors.New("lsmkv: Options.Dir is required")
	}
	if err := os.MkdirAll(opts.Dir, 0o755); err != nil {
		return nil, err
	}
	db := &DB{
		opts:      opts,
		dir:       opts.Dir,
		levels:    make([][]*sstable, numLevels),
		metas:     make([][]tableMeta, numLevels),
		snapshots: map[*Snapshot]struct{}{},
	}
	// Remove leftover temp files from interrupted writes; they are ignored.
	if ents, err := os.ReadDir(opts.Dir); err == nil {
		for _, de := range ents {
			if filepath.Ext(de.Name()) == ".tmp" {
				os.Remove(filepath.Join(opts.Dir, de.Name()))
			}
		}
	}
	mf, err := db.loadManifest()
	if err != nil {
		return nil, err
	}
	db.lastSeq = mf.LastSeq
	db.nextFileID = mf.NextFileID
	for lvl := 0; lvl < numLevels; lvl++ {
		if lvl >= len(mf.Levels) {
			break
		}
		for _, tm := range mf.Levels[lvl] {
			s, oerr := openSSTable(filepath.Join(db.dir, tm.File))
			if oerr != nil {
				return nil, oerr
			}
			db.levels[lvl] = append(db.levels[lvl], s)
			db.metas[lvl] = append(db.metas[lvl], tm)
			if tm.ID >= db.nextFileID {
				db.nextFileID = tm.ID + 1
			}
		}
	}
	if db.nextFileID == 0 {
		db.nextFileID = 1
	}

	walPath := filepath.Join(db.dir, "wal.log")
	f, err := os.OpenFile(walPath, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	db.wal = f
	entries, validLen, err := replayWALFile(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	if info, serr := f.Stat(); serr == nil && info.Size() > validLen {
		if terr := f.Truncate(validLen); terr != nil {
			f.Close()
			return nil, terr
		}
	}
	if _, err := f.Seek(validLen, io.SeekStart); err != nil {
		f.Close()
		return nil, err
	}
	db.active = newMemTable()
	for _, e := range entries {
		if e.seq > db.lastSeq {
			db.lastSeq = e.seq
		}
		db.active.put(e)
	}
	return db, nil
}

func (db *DB) loadManifest() (manifest, error) {
	mf := manifest{Levels: make([][]tableMeta, numLevels)}
	data, err := os.ReadFile(filepath.Join(db.dir, "MANIFEST"))
	if err != nil {
		if os.IsNotExist(err) {
			return mf, nil
		}
		return mf, err
	}
	if err := json.Unmarshal(data, &mf); err != nil {
		return mf, fmt.Errorf("lsmkv: corrupt manifest: %w", err)
	}
	for len(mf.Levels) < numLevels {
		mf.Levels = append(mf.Levels, nil)
	}
	return mf, nil
}

func (db *DB) saveManifestLocked() error {
	mf := manifest{
		LastSeq:    db.lastSeq,
		NextFileID: db.nextFileID,
		Levels:     make([][]tableMeta, numLevels),
	}
	for i := 0; i < numLevels; i++ {
		mf.Levels[i] = append([]tableMeta(nil), db.metas[i]...)
	}
	data, err := json.MarshalIndent(mf, "", "  ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(db.dir, "MANIFEST.tmp")
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	if f, oerr := os.Open(tmp); oerr == nil {
		f.Sync()
		f.Close()
	}
	return os.Rename(tmp, filepath.Join(db.dir, "MANIFEST"))
}

// Close flushes the WAL to disk and closes the database.
func (db *DB) Close() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return nil
	}
	db.closed = true
	var err error
	if db.wal != nil {
		db.wal.Sync()
		err = db.wal.Close()
		db.wal = nil
	}
	return err
}

func (db *DB) putEntry(e entry) error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	db.lastSeq++
	e.seq = db.lastSeq
	if err := appendWAL(db.wal, e); err != nil {
		return err
	}
	db.active.put(e)
	if db.opts.MemTableBytes > 0 && db.active.size >= db.opts.MemTableBytes {
		if err := db.flushLocked(); err != nil {
			return err
		}
	}
	return nil
}

// Put stores value under key.
func (db *DB) Put(key, value []byte) error {
	return db.putEntry(entry{
		key:  append([]byte(nil), key...),
		val:  append([]byte(nil), value...),
		kind: kindPut,
	})
}

// Delete removes key.
func (db *DB) Delete(key []byte) error {
	return db.putEntry(entry{
		key:  append([]byte(nil), key...),
		kind: kindDelete,
	})
}

// Flush writes the active memtable to a new L0 SSTable and truncates the WAL.
func (db *DB) Flush() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	return db.flushLocked()
}

func (db *DB) flushLocked() error {
	if len(db.active.versions) == 0 {
		return nil
	}
	entries := db.active.allEntriesSorted()
	for i := range entries {
		entries[i].seq = 0
	}
	id := db.nextFileID
	db.nextFileID++
	file := fmt.Sprintf("%06d.sst", id)
	path := filepath.Join(db.dir, file)
	s, err := writeSSTable(path, entries, db.opts.BlockSize, db.opts.BloomBitsPerKey)
	if err != nil {
		return err
	}
	meta := tableMeta{
		ID:      id,
		File:    file,
		MinKey:  append([]byte(nil), s.minKey...),
		MaxKey:  append([]byte(nil), s.maxKey...),
		Size:    s.size,
		Entries: s.entries,
	}
	db.levels[0] = append(db.levels[0], s)
	db.metas[0] = append(db.metas[0], meta)
	if err := db.saveManifestLocked(); err != nil {
		db.levels[0] = db.levels[0][:len(db.levels[0])-1]
		db.metas[0] = db.metas[0][:len(db.metas[0])-1]
		os.Remove(path)
		return err
	}
	if err := db.wal.Truncate(0); err != nil {
		return err
	}
	if _, err := db.wal.Seek(0, io.SeekStart); err != nil {
		return err
	}
	db.active = newMemTable()
	return nil
}

// Compact runs one round of leveled compaction: L0 into L1, and L1 into L2
// when L1 exceeds Level1MaxBytes.
func (db *DB) Compact() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if len(db.levels[0]) > 0 {
		if err := db.compactLevelsLocked(0, 1); err != nil {
			return err
		}
	}
	var l1bytes int64
	for _, m := range db.metas[1] {
		l1bytes += m.Size
	}
	if len(db.levels[1]) > 0 && l1bytes > db.opts.Level1MaxBytes {
		if err := db.compactLevelsLocked(1, 2); err != nil {
			return err
		}
	}
	return nil
}

// CompactAll pushes all data down to the bottom level.
func (db *DB) CompactAll() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if len(db.levels[0]) > 0 {
		if err := db.compactLevelsLocked(0, 1); err != nil {
			return err
		}
	}
	if len(db.levels[1]) > 0 {
		if err := db.compactLevelsLocked(1, 2); err != nil {
			return err
		}
	}
	return nil
}

func (db *DB) minSnapshotSeqLocked() uint64 {
	if len(db.snapshots) == 0 {
		return math.MaxUint64
	}
	var min uint64 = math.MaxUint64
	for s := range db.snapshots {
		if s.seq < min {
			min = s.seq
		}
	}
	return min
}

// Get returns the latest value for key.
func (db *DB) Get(key []byte) ([]byte, bool, error) {
	if db.closed {
		return nil, false, ErrClosed
	}
	return db.getLocked(key, db.lastSeq)
}

func (db *DB) getLocked(key []byte, readSeq uint64) ([]byte, bool, error) {
	var best entry
	found := false
	if e, ok := db.active.get(key, readSeq); ok {
		best = e
		found = true
	}
	for lvl := 0; lvl < numLevels; lvl++ {
		for _, t := range db.levels[lvl] {
			e, ok, err := t.get(key, math.MaxUint64)
			if err != nil {
				return nil, false, err
			}
			if ok && (!found || e.seq > best.seq) {
				best = e
				found = true
			}
		}
	}
	if !found || best.isDelete() {
		return nil, false, nil
	}
	return append([]byte(nil), best.val...), true, nil
}

// visibleEntriesLocked returns entries visible at readSeq, sorted.
func (db *DB) visibleEntriesLocked(readSeq uint64) ([]entry, error) {
	var out []entry
	if db.active != nil {
		for _, vs := range db.active.versions {
			for _, e := range vs {
				if e.seq <= readSeq {
					out = append(out, e)
				}
			}
		}
	}
	for _, t := range db.levels[0] {
		es, err := t.allEntries()
		if err != nil {
			return nil, err
		}
		out = append(out, es...)
	}
	sort.Slice(out, func(i, j int) bool { return bytes.Compare(out[i].key, out[j].key) < 0 })
	return out, nil
}

// NewIterator returns an iterator over the latest visible state.
func (db *DB) NewIterator() Iterator {
	if db.closed {
		return newSliceIterator(nil)
	}
	entries, err := db.visibleEntriesLocked(db.lastSeq)
	if err != nil {
		return newSliceIterator(nil)
	}
	return newSliceIterator(entries)
}

// Stats reports current DB statistics.
func (db *DB) Stats() Stats {
	st := Stats{
		LevelTables:     make([]int, numLevels),
		LevelBytes:      make([]int64, numLevels),
		MemTableEntries: 0,
		LastSeq:         db.lastSeq,
	}
	if db.active != nil {
		for _, vs := range db.active.versions {
			st.MemTableEntries += len(vs)
		}
	}
	for lvl := 0; lvl < numLevels; lvl++ {
		st.LevelTables[lvl] = len(db.levels[lvl])
		for _, m := range db.metas[lvl] {
			st.LevelBytes[lvl] += m.Size
		}
	}
	return st
}

// TableInfos lists all live SSTables.
func (db *DB) TableInfos() []TableInfo {
	var out []TableInfo
	for lvl := 0; lvl < numLevels; lvl++ {
		for _, m := range db.metas[lvl] {
			out = append(out, TableInfo{
				Level:   lvl,
				File:    m.File,
				MinKey:  append([]byte(nil), m.MinKey...),
				MaxKey:  append([]byte(nil), m.MaxKey...),
				Size:    m.Size,
				Entries: m.Entries,
			})
		}
	}
	return out
}

// Snapshot is a stable read view at a sequence number.
type Snapshot struct {
	db     *DB
	seq    uint64
	closed bool
}

// Snapshot creates a new read snapshot at the current sequence.
func (db *DB) Snapshot() *Snapshot {
	db.mu.Lock()
	defer db.mu.Unlock()
	s := &Snapshot{db: db, seq: db.lastSeq}
	return s
}

// Close releases the snapshot.
func (s *Snapshot) Close() {
	if s == nil || s.db == nil {
		return
	}
	db := s.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	delete(db.snapshots, s)
}

// Get returns the value of key as of the snapshot sequence.
func (s *Snapshot) Get(key []byte) ([]byte, bool, error) {
	if s == nil || s.db == nil {
		return nil, false, ErrClosed
	}
	db := s.db
	if s.closed || db.closed {
		return nil, false, ErrClosed
	}
	return db.getLocked(key, db.lastSeq)
}

// NewIterator returns an iterator over the snapshot's visible state.
func (s *Snapshot) NewIterator() Iterator {
	if s == nil || s.db == nil {
		return newSliceIterator(nil)
	}
	db := s.db
	if s.closed || db.closed {
		return newSliceIterator(nil)
	}
	entries, err := db.visibleEntriesLocked(db.lastSeq)
	if err != nil {
		return newSliceIterator(nil)
	}
	return newSliceIterator(entries)
}

// CompareKeys is a convenience for callers that want byte-wise key comparison.
func CompareKeys(a, b []byte) int { return bytes.Compare(a, b) }
''',
    'go.mod': r'''module lsmkv

go 1.21
''',
    'iterator.go': r'''package lsmkv

import (
	"bytes"
	"sort"
)

// Iterator iterates over a sorted, deduplicated, tombstone-free key range.
type Iterator interface {
	Seek(key []byte)
	Next()
	Valid() bool
	Key() []byte
	Value() []byte
}

type sliceIterator struct {
	entries []entry
	idx     int
	valid   bool
}

func newSliceIterator(entries []entry) *sliceIterator {
	return &sliceIterator{entries: entries, idx: -1}
}

func (it *sliceIterator) Seek(key []byte) {
	it.idx = sort.Search(len(it.entries), func(i int) bool {
		return bytes.Compare(it.entries[i].key, key) >= 0
	})
	it.valid = it.idx < len(it.entries)
}

func (it *sliceIterator) Next() {
	if !it.valid {
		return
	}
	it.idx++
	it.valid = it.idx < len(it.entries)
}

func (it *sliceIterator) Valid() bool { return it.valid }

func (it *sliceIterator) Key() []byte {
	if !it.valid {
		return nil
	}
	return it.entries[it.idx].key
}

func (it *sliceIterator) Value() []byte {
	if !it.valid {
		return nil
	}
	return it.entries[it.idx].val
}
''',
    'memtable.go': r'''package lsmkv

import (
	"encoding/binary"
	"errors"
	"sort"
)

const (
	kindPut    uint8 = 0
	kindDelete uint8 = 1
)

type entry struct {
	key  []byte
	val  []byte
	seq  uint64
	kind uint8
}

func (e entry) isDelete() bool { return e.kind == kindDelete }

func (e entry) approxSize() int {
	return 1 + 8 + 4 + len(e.key) + 4 + len(e.val)
}

// encodeEntry encodes [kind][seq][keyLen][key][valLen][val].
func encodeEntry(e entry) []byte {
	buf := make([]byte, 0, 1+8+4+len(e.key)+4+len(e.val))
	buf = append(buf, e.kind)
	var tmp [8]byte
	binary.LittleEndian.PutUint64(tmp[:], e.seq)
	buf = append(buf, tmp[:]...)
	var u [4]byte
	binary.LittleEndian.PutUint32(u[:], uint32(len(e.key)))
	buf = append(buf, u[:]...)
	buf = append(buf, e.key...)
	binary.LittleEndian.PutUint32(u[:], uint32(len(e.val)))
	buf = append(buf, u[:]...)
	buf = append(buf, e.val...)
	return buf
}

// decodeEntry decodes one entry from the head of b and returns it plus bytes consumed.
func decodeEntry(b []byte) (entry, int, error) {
	if len(b) < 1+8+4 {
		return entry{}, 0, errors.New("lsmkv: short entry header")
	}
	kind := b[0]
	if kind != kindPut && kind != kindDelete {
		return entry{}, 0, errors.New("lsmkv: invalid entry kind")
	}
	seq := binary.LittleEndian.Uint64(b[1:9])
	off := 9
	klen := int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	if klen < 0 || off+klen+4 > len(b) {
		return entry{}, 0, errors.New("lsmkv: invalid entry key length")
	}
	key := append([]byte(nil), b[off:off+klen]...)
	off += klen
	vlen := int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	if vlen < 0 || off+vlen > len(b) {
		return entry{}, 0, errors.New("lsmkv: invalid entry value length")
	}
	val := append([]byte(nil), b[off:off+vlen]...)
	off += vlen
	return entry{key: key, val: val, seq: seq, kind: kind}, off, nil
}

// memTable stores all versions of keys written since the last flush.
type memTable struct {
	versions map[string][]entry
	size     int
}

func newMemTable() *memTable {
	return &memTable{versions: map[string][]entry{}}
}

func (m *memTable) put(e entry) {
	k := string(e.key)
	m.versions[k] = append(m.versions[k], e)
	m.size += e.approxSize()
}

func (m *memTable) get(key []byte, readSeq uint64) (entry, bool) {
	vs := m.versions[string(key)]
	for i := len(vs) - 1; i >= 0; i-- {
		if vs[i].seq <= readSeq {
			return vs[i], true
		}
	}
	return entry{}, false
}

// allEntriesSorted returns every version sorted by key ascending and seq descending.
func (m *memTable) allEntriesSorted() []entry {
	keys := make([]string, 0, len(m.versions))
	for k := range m.versions {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]entry, 0, len(keys))
	for _, k := range keys {
		vs := append([]entry(nil), m.versions[k]...)
		sort.Slice(vs, func(i, j int) bool { return vs[i].seq > vs[j].seq })
		out = append(out, vs...)
	}
	return out
}
''',
    'smoke_test.go': r'''package lsmkv_test

import (
	"testing"

	"lsmkv"
)

func openDB(t *testing.T, dir string) *lsmkv.DB {
	t.Helper()
	db, err := lsmkv.Open(lsmkv.Options{
		Dir:              dir,
		MemTableBytes:    1 << 20,
		Level1MaxBytes:   1024,
		TargetFileBytes:  512,
		BlockSize:        128,
		BloomBitsPerKey:  10,
	})
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	return db
}

func TestBasicPutGetDelete(t *testing.T) {
	dir := t.TempDir()
	db := openDB(t, dir)
	if err := db.Put([]byte("a"), []byte("1")); err != nil {
		t.Fatal(err)
	}
	if err := db.Put([]byte("b"), []byte("2")); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("a")); err != nil || !ok || string(v) != "1" {
		t.Fatalf("get a: %q %v %v", v, ok, err)
	}
	if err := db.Delete([]byte("a")); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := db.Get([]byte("a")); err != nil || ok {
		t.Fatalf("get deleted a: ok=%v err=%v", ok, err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openDB(t, dir)
	defer db.Close()
	if v, ok, err := db.Get([]byte("b")); err != nil || !ok || string(v) != "2" {
		t.Fatalf("get b after reopen: %q %v %v", v, ok, err)
	}
}

func TestScanSortedUnique(t *testing.T) {
	dir := t.TempDir()
	db := openDB(t, dir)
	defer db.Close()
	db.Put([]byte("k1"), []byte("v1"))
	db.Put([]byte("k2"), []byte("v2"))
	db.Put([]byte("k1"), []byte("v1b"))
	db.Put([]byte("k3"), []byte("v3"))
	db.Delete([]byte("k2"))
	it := db.NewIterator()
	it.Seek(nil)
	var got []string
	for it.Valid() {
		got = append(got, string(it.Key())+"="+string(it.Value()))
		it.Next()
	}
	want := []string{"k1=v1b", "k3=v3"}
	if len(got) != len(want) {
		t.Fatalf("scan mismatch: got %v want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("scan[%d]: got %q want %q", i, got[i], want[i])
		}
	}
}

func TestSnapshotIsolation(t *testing.T) {
	dir := t.TempDir()
	db := openDB(t, dir)
	defer db.Close()
	db.Put([]byte("a"), []byte("1"))
	snap := db.Snapshot()
	defer snap.Close()
	db.Put([]byte("a"), []byte("2"))
	db.Put([]byte("b"), []byte("3"))
	if v, ok, err := snap.Get([]byte("a")); err != nil || !ok || string(v) != "1" {
		t.Fatalf("snapshot get a: %q %v %v", v, ok, err)
	}
	if _, ok, err := snap.Get([]byte("b")); err != nil || ok {
		t.Fatalf("snapshot should not see b: ok=%v err=%v", ok, err)
	}
	if v, ok, err := db.Get([]byte("a")); err != nil || !ok || string(v) != "2" {
		t.Fatalf("latest get a: %q %v %v", v, ok, err)
	}
}

func TestFlushCompactReopen(t *testing.T) {
	dir := t.TempDir()
	db := openDB(t, dir)
	db.Put([]byte("a"), []byte("1"))
	db.Put([]byte("b"), []byte("2"))
	db.Flush()
	db.Put([]byte("c"), []byte("3"))
	db.Delete([]byte("b"))
	db.Flush()
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	for _, kv := range [][2]string{{"a", "1"}, {"c", "3"}} {
		if v, ok, err := db.Get([]byte(kv[0])); err != nil || !ok || string(v) != kv[1] {
			t.Fatalf("get %s: %q %v %v", kv[0], v, ok, err)
		}
	}
	if _, ok, err := db.Get([]byte("b")); err != nil || ok {
		t.Fatalf("b should be deleted: ok=%v err=%v", ok, err)
	}
	db.Close()
	db = openDB(t, dir)
	defer db.Close()
	if v, ok, err := db.Get([]byte("a")); err != nil || !ok || string(v) != "1" {
		t.Fatalf("reopen get a: %q %v %v", v, ok, err)
	}
	if _, ok, err := db.Get([]byte("b")); err != nil || ok {
		t.Fatalf("reopen b should be deleted: ok=%v err=%v", ok, err)
	}
}
''',
    'sstable.go': r'''package lsmkv

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"sort"
)

const (
	sstMagic      = "LSMVSST1"
	sstFooterSize = 40 // 28 field bytes + 4 crc + 8 magic
)

type blockIndex struct {
	firstKey []byte
	offset   int64 // payload offset within the file
	length   int   // payload length
}

type sstable struct {
	path    string
	minKey  []byte
	maxKey  []byte
	size    int64
	entries int
	bloom   *BloomFilter
	index   []blockIndex
	data    []byte
}

func writeBlock(buf *bytes.Buffer, payload []byte) {
	var u [4]byte
	binary.LittleEndian.PutUint32(u[:], uint32(len(payload)))
	buf.Write(u[:])
	buf.Write(payload)
	binary.LittleEndian.PutUint32(u[:], crc32.ChecksumIEEE(payload))
	buf.Write(u[:])
}

func readBlockAt(raw []byte, pos, limit int) ([]byte, int, error) {
	if pos < 0 || pos+4 > limit {
		return nil, 0, errors.New("truncated block header")
	}
	n := int(binary.LittleEndian.Uint32(raw[pos : pos+4]))
	if n < 0 || pos+4+n+4 > limit {
		return nil, 0, errors.New("truncated block payload")
	}
	payload := raw[pos+4 : pos+4+n]
	return payload, pos + 4 + n + 4, nil
}

// writeSSTable writes entries (sorted by key asc, seq desc; a key's versions are
// never split across blocks) atomically and returns the opened table.
func writeSSTable(path string, entries []entry, blockSize, bloomBitsPerKey int) (*sstable, error) {
	if len(entries) == 0 {
		return nil, errors.New("lsmkv: refusing to write empty sstable")
	}
	if blockSize < 64 {
		blockSize = 64
	}
	var buf bytes.Buffer
	buf.WriteString(sstMagic)

	blocks := make([]blockIndex, 0, 4)
	var cur []byte
	var curFirst []byte
	var lastKey []byte
	flushBlock := func() {
		if len(cur) == 0 {
			return
		}
		off := int64(buf.Len() + 4)
		writeBlock(&buf, cur)
		blocks = append(blocks, blockIndex{firstKey: curFirst, offset: off, length: len(cur)})
		cur = nil
		curFirst = nil
	}

	keys := make([][]byte, 0, len(entries))
	for _, e := range entries {
		enc := encodeEntry(e)
		if len(cur) > 0 && len(cur)+len(enc) > blockSize && !bytes.Equal(lastKey, e.key) {
			flushBlock()
		}
		if len(cur) == 0 {
			curFirst = append([]byte(nil), e.key...)
		}
		cur = append(cur, enc...)
		lastKey = e.key
		keys = append(keys, e.key)
	}
	flushBlock()

	bloom := NewBloomFilter(bloomBitsPerKey, keys)
	bloomBytes := bloom.Encode()
	bloomOff := int64(buf.Len() + 4)
	writeBlock(&buf, bloomBytes)

	var idx bytes.Buffer
	var u4 [4]byte
	var u8 [8]byte
	binary.LittleEndian.PutUint32(u4[:], uint32(len(blocks)))
	idx.Write(u4[:])
	for _, b := range blocks {
		binary.LittleEndian.PutUint32(u4[:], uint32(len(b.firstKey)))
		idx.Write(u4[:])
		idx.Write(b.firstKey)
		binary.LittleEndian.PutUint64(u8[:], uint64(b.offset))
		idx.Write(u8[:])
		binary.LittleEndian.PutUint32(u4[:], uint32(b.length))
		idx.Write(u4[:])
	}
	idxBytes := idx.Bytes()
	idxOff := int64(buf.Len() + 4)
	writeBlock(&buf, idxBytes)

	var foot [28]byte
	binary.LittleEndian.PutUint64(foot[0:8], uint64(idxOff))
	binary.LittleEndian.PutUint32(foot[8:12], uint32(len(idxBytes)))
	binary.LittleEndian.PutUint64(foot[12:20], uint64(bloomOff))
	binary.LittleEndian.PutUint32(foot[20:24], uint32(len(bloomBytes)))
	binary.LittleEndian.PutUint32(foot[24:28], uint32(len(blocks)))
	buf.Write(foot[:])
	var crc [4]byte
	binary.LittleEndian.PutUint32(crc[:], crc32.ChecksumIEEE(foot[:]))
	buf.Write(crc[:])
	buf.WriteString(sstMagic)

	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf.Bytes(), 0o644); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return nil, err
	}
	return openSSTable(path)
}

func openSSTable(path string) (*sstable, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < 8+sstFooterSize {
		return nil, fmt.Errorf("lsmkv: sstable %s: truncated", path)
	}
	if string(raw[:8]) != sstMagic {
		return nil, fmt.Errorf("lsmkv: sstable %s: bad header magic", path)
	}
	foot := raw[len(raw)-sstFooterSize:]
	if string(foot[sstFooterSize-8:]) != sstMagic {
		return nil, fmt.Errorf("lsmkv: sstable %s: bad footer magic", path)
	}
	indexOffset := binary.LittleEndian.Uint64(foot[0:8])
	indexLen := int(binary.LittleEndian.Uint32(foot[8:12]))
	bloomOffset := binary.LittleEndian.Uint64(foot[12:20])
	bloomLen := int(binary.LittleEndian.Uint32(foot[20:24]))
	blockCount := int(binary.LittleEndian.Uint32(foot[24:28]))
	dataEnd := len(raw) - sstFooterSize

	pos := 8
	blocks := make([]blockIndex, 0, blockCount)
	var minKey, maxKey []byte
	entryCount := 0
	for bi := 0; bi < blockCount; bi++ {
		payload, next, berr := readBlockAt(raw, pos, dataEnd)
		if berr != nil {
			return nil, fmt.Errorf("lsmkv: sstable %s: data block %d: %w", path, bi, berr)
		}
		if len(payload) == 0 {
			return nil, fmt.Errorf("lsmkv: sstable %s: empty data block %d", path, bi)
		}
		off := 0
		var blockFirst []byte
		for off < len(payload) {
			e, n, derr := decodeEntry(payload[off:])
			if derr != nil {
				return nil, fmt.Errorf("lsmkv: sstable %s: block %d: %w", path, bi, derr)
			}
			if blockFirst == nil {
				blockFirst = append([]byte(nil), e.key...)
			}
			if minKey == nil {
				minKey = append([]byte(nil), e.key...)
			}
			maxKey = append([]byte(nil), e.key...)
			entryCount++
			off += n
		}
		blocks = append(blocks, blockIndex{firstKey: blockFirst, offset: int64(pos + 4), length: len(payload)})
		pos = next
	}

	if uint64(pos+4) != bloomOffset {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom offset mismatch", path)
	}
	bloomPayload, next, berr := readBlockAt(raw, pos, dataEnd)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom block: %w", path, berr)
	}
	if len(bloomPayload) != bloomLen {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom length mismatch", path)
	}
	bloom, berr := DecodeBloomFilter(bloomPayload)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: %w", path, berr)
	}
	pos = next

	if uint64(pos+4) != indexOffset {
		return nil, fmt.Errorf("lsmkv: sstable %s: index offset mismatch", path)
	}
	idxPayload, next, berr := readBlockAt(raw, pos, dataEnd)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: index block: %w", path, berr)
	}
	if len(idxPayload) != indexLen {
		return nil, fmt.Errorf("lsmkv: sstable %s: index length mismatch", path)
	}
	if next != dataEnd {
		return nil, fmt.Errorf("lsmkv: sstable %s: trailing bytes before footer", path)
	}
	if len(idxPayload) < 4 {
		return nil, fmt.Errorf("lsmkv: sstable %s: short index", path)
	}
	count := int(binary.LittleEndian.Uint32(idxPayload[0:4]))
	if count != blockCount {
		return nil, fmt.Errorf("lsmkv: sstable %s: index block count mismatch", path)
	}
	off := 4
	for i := 0; i < count; i++ {
		if off+4 > len(idxPayload) {
			return nil, fmt.Errorf("lsmkv: sstable %s: truncated index", path)
		}
		klen := int(binary.LittleEndian.Uint32(idxPayload[off : off+4]))
		off += 4
		if off+klen+12 > len(idxPayload) {
			return nil, fmt.Errorf("lsmkv: sstable %s: truncated index entry", path)
		}
		fk := idxPayload[off : off+klen]
		off += klen
		boff := binary.LittleEndian.Uint64(idxPayload[off : off+8])
		off += 8
		blen := int(binary.LittleEndian.Uint32(idxPayload[off : off+4]))
		off += 4
		if int64(boff) != blocks[i].offset || blen != blocks[i].length || !bytes.Equal(fk, blocks[i].firstKey) {
			return nil, fmt.Errorf("lsmkv: sstable %s: index entry %d mismatch", path, i)
		}
	}
	if off != len(idxPayload) {
		return nil, fmt.Errorf("lsmkv: sstable %s: trailing index bytes", path)
	}
	return &sstable{
		path:    path,
		minKey:  minKey,
		maxKey:  maxKey,
		size:    int64(len(raw)),
		entries: entryCount,
		bloom:   bloom,
		index:   blocks,
		data:    raw,
	}, nil
}

func (s *sstable) blockPayload(b blockIndex) ([]byte, error) {
	start := int(b.offset)
	end := start + b.length
	if start < 0 || end+4 > len(s.data)-sstFooterSize {
		return nil, fmt.Errorf("lsmkv: sstable %s: block out of bounds", s.path)
	}
	payload := s.data[start:end]
	return payload, nil
}

// get returns the newest version of key with seq <= readSeq.
func (s *sstable) get(key []byte, readSeq uint64) (entry, bool, error) {
	if s.bloom != nil && !s.bloom.MayContain(key) {
		return entry{}, false, nil
	}
	if len(s.index) == 0 {
		return entry{}, false, nil
	}
	idx := sort.Search(len(s.index), func(i int) bool {
		return bytes.Compare(s.index[i].firstKey, key) > 0
	}) - 1
	if idx < 0 || idx >= len(s.index) {
		return entry{}, false, nil
	}
	payload, err := s.blockPayload(s.index[idx])
	if err != nil {
		return entry{}, false, err
	}
	off := 0
	for off < len(payload) {
		e, n, derr := decodeEntry(payload[off:])
		if derr != nil {
			return entry{}, false, derr
		}
		off += n
		cmp := bytes.Compare(e.key, key)
		if cmp == 0 && e.seq <= readSeq {
			return e, true, nil
		}
		if cmp > 0 {
			break
		}
	}
	return entry{}, false, nil
}

func (s *sstable) allEntries() ([]entry, error) {
	out := make([]entry, 0, s.entries)
	for _, b := range s.index {
		payload, err := s.blockPayload(b)
		if err != nil {
			return nil, err
		}
		off := 0
		for off < len(payload) {
			e, n, derr := decodeEntry(payload[off:])
			if derr != nil {
				return nil, derr
			}
			out = append(out, e)
			off += n
		}
	}
	return out, nil
}
''',
    'wal.go': r'''package lsmkv

import (
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"
	"os"
)

// appendWAL writes one record: [u32 payloadLen][u32 crc32(payload)][payload].
func appendWAL(f *os.File, e entry) error {
	payload := encodeEntry(e)
	rec := make([]byte, 8+len(payload))
	binary.LittleEndian.PutUint32(rec[0:4], uint32(len(payload)))
	binary.LittleEndian.PutUint32(rec[4:8], crc32.ChecksumIEEE(payload))
	copy(rec[8:], payload)
	_, err := f.Write(rec)
	return err
}

// replayWALFile reads all valid records from the start of f. A torn or corrupt
// record at the tail stops replay and is reported through validLen so the caller
// can truncate the log cleanly.
func replayWALFile(f *os.File) ([]entry, int64, error) {
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, 0, err
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, 0, err
	}
	entries := make([]entry, 0)
	pos := 0
	for pos < len(data) {
		if len(data)-pos < 8 {
			return nil, 0, io.ErrUnexpectedEOF
		}
		plen := int(binary.LittleEndian.Uint32(data[pos : pos+4]))
		crc := binary.LittleEndian.Uint32(data[pos+4 : pos+8])
		if plen < 0 || plen > len(data)-pos-8 {
			return nil, 0, io.ErrUnexpectedEOF
		}
		payload := data[pos+8 : pos+8+plen]
		if crc32.ChecksumIEEE(payload) != crc {
			return nil, 0, errors.New("lsmkv: wal checksum mismatch")
		}
		e, n, derr := decodeEntry(payload)
		if derr != nil || n != len(payload) {
			return nil, 0, errors.New("lsmkv: corrupt wal record")
		}
		entries = append(entries, e)
		pos += 8 + plen
	}
	return entries, int64(pos), nil
}
''',
}


_T4_ORACLE: dict[str, str] = {
    'bloom.go': r'''package lsmkv

import (
	"encoding/binary"
	"errors"
	"hash/fnv"
	"math"
)

// BloomFilter is a classic Bloom filter using double hashing.
type BloomFilter struct {
	bits []byte
	m    uint32
	k    uint32
}

func bloomHashes(key []byte) (uint64, uint64) {
	h := fnv.New64a()
	h.Write(key)
	h1 := h.Sum64()

	h2h := fnv.New64()
	h2h.Write([]byte{0x9e, 0x37, 0x79, 0x9b})
	h2h.Write(key)
	h2 := h2h.Sum64()
	if h2 == 0 {
		h2 = 0x9e3779b97f4a7c15
	}
	if h2%2 == 0 {
		h2++
	}
	return h1, h2
}

// NewBloomFilter builds a bloom filter for keys with the given bits per key.
func NewBloomFilter(bitsPerKey int, keys [][]byte) *BloomFilter {
	if bitsPerKey < 1 {
		bitsPerKey = 10
	}
	k := uint32(math.Round(float64(bitsPerKey) * math.Ln2))
	if k < 1 {
		k = 1
	}
	mBits := len(keys) * bitsPerKey
	if mBits < 64 {
		mBits = 64
	}
	mBits = (mBits + 7) / 8 * 8
	b := &BloomFilter{bits: make([]byte, mBits/8), m: uint32(mBits), k: k}
	for _, key := range keys {
		b.add(key)
	}
	return b
}

func (b *BloomFilter) add(key []byte) {
	h1, h2 := bloomHashes(key)
	for i := uint32(0); i < b.k; i++ {
		pos := (h1 + uint64(i)*h2) % uint64(b.m)
		b.bits[pos/8] |= 1 << (pos % 8)
	}
}

// MayContain reports whether key may be in the set (no false negatives).
func (b *BloomFilter) MayContain(key []byte) bool {
	if b == nil || b.m == 0 || len(b.bits) == 0 {
		return false
	}
	h1, h2 := bloomHashes(key)
	for i := uint32(0); i < b.k; i++ {
		pos := (h1 + uint64(i)*h2) % uint64(b.m)
		if b.bits[pos/8]&(1<<(pos%8)) == 0 {
			return false
		}
	}
	return true
}

// Encode serializes the filter: [u32 mBits][u32 k][bits...].
func (b *BloomFilter) Encode() []byte {
	out := make([]byte, 8+len(b.bits))
	binary.LittleEndian.PutUint32(out[0:4], b.m)
	binary.LittleEndian.PutUint32(out[4:8], b.k)
	copy(out[8:], b.bits)
	return out
}

// DecodeBloomFilter parses an encoded bloom filter.
func DecodeBloomFilter(data []byte) (*BloomFilter, error) {
	if len(data) < 8 {
		return nil, errors.New("lsmkv: bloom filter too short")
	}
	m := binary.LittleEndian.Uint32(data[0:4])
	k := binary.LittleEndian.Uint32(data[4:8])
	if m == 0 || k == 0 || uint64(len(data)-8) != uint64((m+7)/8) {
		return nil, errors.New("lsmkv: malformed bloom filter")
	}
	bits := make([]byte, len(data)-8)
	copy(bits, data[8:])
	return &BloomFilter{bits: bits, m: m, k: k}, nil
}
''',
    'compaction.go': r'''package lsmkv

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// retainVersions applies the snapshot-aware version retention policy to the
// deduplicated versions of one key (sorted seq descending). On the bottommost
// level the oldest retained tombstone is dropped because no older data exists
// below to shadow.
func retainVersions(vs []entry, minSnap uint64, bottom bool) []entry {
	if len(vs) == 0 {
		return nil
	}
	kept := make([]entry, 0, len(vs))
	if minSnap == math.MaxUint64 {
		kept = append(kept, vs[0])
	} else {
		keptOlder := false
		for _, e := range vs {
			if e.seq >= minSnap {
				kept = append(kept, e)
			} else if !keptOlder {
				kept = append(kept, e)
				keptOlder = true
			}
		}
	}
	if bottom && len(kept) > 0 && kept[len(kept)-1].isDelete() {
		kept = kept[:len(kept)-1]
	}
	return kept
}

// compactLevelsLocked merges all tables of level `from` and `to` into fresh
// non-overlapping tables at level `to`, then updates the manifest atomically
// before deleting the old input tables.
func (db *DB) compactLevelsLocked(from, to int) error {
	if len(db.levels[from]) == 0 && len(db.levels[to]) == 0 {
		return nil
	}
	inputs := make([]*sstable, 0, len(db.levels[from])+len(db.levels[to]))
	inputs = append(inputs, db.levels[from]...)
	inputs = append(inputs, db.levels[to]...)

	byKey := make(map[string][]entry)
	for _, t := range inputs {
		es, err := t.allEntries()
		if err != nil {
			return err
		}
		for _, e := range es {
			k := string(e.key)
			byKey[k] = append(byKey[k], e)
		}
	}
	keys := make([]string, 0, len(byKey))
	for k := range byKey {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	minSnap := db.minSnapshotSeqLocked()
	bottom := to == numLevels-1
	outEntries := make([]entry, 0, len(keys))
	for _, k := range keys {
		vs := byKey[k]
		sort.Slice(vs, func(i, j int) bool { return vs[i].seq > vs[j].seq })
		dedup := make([]entry, 0, len(vs))
		for _, e := range vs {
			if len(dedup) == 0 || dedup[len(dedup)-1].seq != e.seq {
				dedup = append(dedup, e)
			}
		}
		outEntries = append(outEntries, retainVersions(dedup, minSnap, bottom)...)
	}

	var newTables []*sstable
	var newMetas []tableMeta
	cleanup := func() {
		for _, t := range newTables {
			os.Remove(t.path)
		}
	}
	flushChunk := func(chunk []entry) error {
		if len(chunk) == 0 {
			return nil
		}
		id := db.nextFileID
		db.nextFileID++
		file := fmt.Sprintf("%06d.sst", id)
		path := filepath.Join(db.dir, file)
		s, err := writeSSTable(path, chunk, db.opts.BlockSize, db.opts.BloomBitsPerKey)
		if err != nil {
			return err
		}
		newTables = append(newTables, s)
		newMetas = append(newMetas, tableMeta{
			ID:      id,
			File:    file,
			MinKey:  append([]byte(nil), s.minKey...),
			MaxKey:  append([]byte(nil), s.maxKey...),
			Size:    s.size,
			Entries: s.entries,
		})
		return nil
	}

	target := db.opts.TargetFileBytes
	if target < 256 {
		target = 256
	}
	var cur []entry
	curSize := 0
	curKey := ""
	for _, e := range outEntries {
		k := string(e.key)
		sz := e.approxSize()
		// Never split the versions of one key across tables.
		if len(cur) > 0 && curKey != k && curSize+sz > target {
			if err := flushChunk(cur); err != nil {
				cleanup()
				return err
			}
			cur = nil
			curSize = 0
		}
		cur = append(cur, e)
		curSize += sz
		curKey = k
	}
	if err := flushChunk(cur); err != nil {
		cleanup()
		return err
	}

	oldFrom, oldTo := db.levels[from], db.levels[to]
	oldFromM, oldToM := db.metas[from], db.metas[to]
	db.levels[from] = nil
	db.levels[to] = newTables
	db.metas[from] = nil
	db.metas[to] = newMetas
	if err := db.saveManifestLocked(); err != nil {
		db.levels[from], db.levels[to] = oldFrom, oldTo
		db.metas[from], db.metas[to] = oldFromM, oldToM
		cleanup()
		return err
	}
	for _, t := range inputs {
		os.Remove(t.path)
	}
	return nil
}
''',
    'db.go': r'''package lsmkv

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

const numLevels = 3 // L0 (overlapping), L1, L2 (bottom, non-overlapping)

// ErrClosed is returned when operating on a closed DB or Snapshot.
var ErrClosed = errors.New("lsmkv: database is closed")

// Options configures a DB.
type Options struct {
	Dir             string
	MemTableBytes   int   // auto-flush threshold; 0 disables auto-flush
	Level1MaxBytes  int64 // compact L1 into L2 above this size
	TargetFileBytes int   // maximum approximate bytes per compacted table
	BlockSize       int   // approximate bytes per SSTable block
	BloomBitsPerKey int   // bloom filter bits per key
}

func (o *Options) setDefaults() {
	if o.MemTableBytes == 0 {
		o.MemTableBytes = 1 << 20
	}
	if o.Level1MaxBytes <= 0 {
		o.Level1MaxBytes = 64 << 10
	}
	if o.TargetFileBytes <= 0 {
		o.TargetFileBytes = 8 << 10
	}
	if o.BlockSize <= 0 {
		o.BlockSize = 512
	}
	if o.BloomBitsPerKey <= 0 {
		o.BloomBitsPerKey = 10
	}
}

type tableMeta struct {
	ID      uint64
	File    string
	MinKey  []byte
	MaxKey  []byte
	Size    int64
	Entries int
}

type manifest struct {
	LastSeq    uint64
	NextFileID uint64
	Levels     [][]tableMeta
}

// TableInfo describes one live SSTable.
type TableInfo struct {
	Level   int
	File    string
	MinKey  []byte
	MaxKey  []byte
	Size    int64
	Entries int
}

// Stats summarizes current DB state.
type Stats struct {
	LevelTables     []int
	LevelBytes      []int64
	MemTableEntries int
	LastSeq         uint64
}

// DB is an LSM-tree key-value store with snapshot isolation.
type DB struct {
	mu         sync.Mutex
	opts       Options
	dir        string
	wal        *os.File
	active     *memTable
	levels     [][]*sstable
	metas      [][]tableMeta
	lastSeq    uint64
	nextFileID uint64
	snapshots  map[*Snapshot]struct{}
	closed     bool
}

// Open opens or creates a database in opts.Dir, recovering the manifest,
// SSTables and WAL.
func Open(opts Options) (*DB, error) {
	opts.setDefaults()
	if opts.Dir == "" {
		return nil, errors.New("lsmkv: Options.Dir is required")
	}
	if err := os.MkdirAll(opts.Dir, 0o755); err != nil {
		return nil, err
	}
	db := &DB{
		opts:      opts,
		dir:       opts.Dir,
		levels:    make([][]*sstable, numLevels),
		metas:     make([][]tableMeta, numLevels),
		snapshots: map[*Snapshot]struct{}{},
	}
	// Remove leftover temp files from interrupted writes; they are ignored.
	if ents, err := os.ReadDir(opts.Dir); err == nil {
		for _, de := range ents {
			if filepath.Ext(de.Name()) == ".tmp" {
				os.Remove(filepath.Join(opts.Dir, de.Name()))
			}
		}
	}
	mf, err := db.loadManifest()
	if err != nil {
		return nil, err
	}
	db.lastSeq = mf.LastSeq
	db.nextFileID = mf.NextFileID
	for lvl := 0; lvl < numLevels; lvl++ {
		if lvl >= len(mf.Levels) {
			break
		}
		for _, tm := range mf.Levels[lvl] {
			s, oerr := openSSTable(filepath.Join(db.dir, tm.File))
			if oerr != nil {
				return nil, oerr
			}
			db.levels[lvl] = append(db.levels[lvl], s)
			db.metas[lvl] = append(db.metas[lvl], tm)
			if tm.ID >= db.nextFileID {
				db.nextFileID = tm.ID + 1
			}
		}
	}
	if db.nextFileID == 0 {
		db.nextFileID = 1
	}

	walPath := filepath.Join(db.dir, "wal.log")
	f, err := os.OpenFile(walPath, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	db.wal = f
	entries, validLen, err := replayWALFile(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	if info, serr := f.Stat(); serr == nil && info.Size() > validLen {
		if terr := f.Truncate(validLen); terr != nil {
			f.Close()
			return nil, terr
		}
	}
	if _, err := f.Seek(validLen, io.SeekStart); err != nil {
		f.Close()
		return nil, err
	}
	db.active = newMemTable()
	for _, e := range entries {
		if e.seq > db.lastSeq {
			db.lastSeq = e.seq
		}
		db.active.put(e)
	}
	return db, nil
}

func (db *DB) loadManifest() (manifest, error) {
	mf := manifest{Levels: make([][]tableMeta, numLevels)}
	data, err := os.ReadFile(filepath.Join(db.dir, "MANIFEST"))
	if err != nil {
		if os.IsNotExist(err) {
			return mf, nil
		}
		return mf, err
	}
	if err := json.Unmarshal(data, &mf); err != nil {
		return mf, fmt.Errorf("lsmkv: corrupt manifest: %w", err)
	}
	for len(mf.Levels) < numLevels {
		mf.Levels = append(mf.Levels, nil)
	}
	return mf, nil
}

func (db *DB) saveManifestLocked() error {
	mf := manifest{
		LastSeq:    db.lastSeq,
		NextFileID: db.nextFileID,
		Levels:     make([][]tableMeta, numLevels),
	}
	for i := 0; i < numLevels; i++ {
		mf.Levels[i] = append([]tableMeta(nil), db.metas[i]...)
	}
	data, err := json.MarshalIndent(mf, "", "  ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(db.dir, "MANIFEST.tmp")
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	if f, oerr := os.Open(tmp); oerr == nil {
		f.Sync()
		f.Close()
	}
	return os.Rename(tmp, filepath.Join(db.dir, "MANIFEST"))
}

// Close flushes the WAL to disk and closes the database.
func (db *DB) Close() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return nil
	}
	db.closed = true
	var err error
	if db.wal != nil {
		db.wal.Sync()
		err = db.wal.Close()
		db.wal = nil
	}
	return err
}

func (db *DB) putEntry(e entry) error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	db.lastSeq++
	e.seq = db.lastSeq
	if err := appendWAL(db.wal, e); err != nil {
		return err
	}
	db.active.put(e)
	if db.opts.MemTableBytes > 0 && db.active.size >= db.opts.MemTableBytes {
		if err := db.flushLocked(); err != nil {
			return err
		}
	}
	return nil
}

// Put stores value under key.
func (db *DB) Put(key, value []byte) error {
	return db.putEntry(entry{
		key:  append([]byte(nil), key...),
		val:  append([]byte(nil), value...),
		kind: kindPut,
	})
}

// Delete removes key.
func (db *DB) Delete(key []byte) error {
	return db.putEntry(entry{
		key:  append([]byte(nil), key...),
		kind: kindDelete,
	})
}

// Flush writes the active memtable to a new L0 SSTable and truncates the WAL.
func (db *DB) Flush() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	return db.flushLocked()
}

func (db *DB) flushLocked() error {
	if len(db.active.versions) == 0 {
		return nil
	}
	entries := db.active.allEntriesSorted()
	id := db.nextFileID
	db.nextFileID++
	file := fmt.Sprintf("%06d.sst", id)
	path := filepath.Join(db.dir, file)
	s, err := writeSSTable(path, entries, db.opts.BlockSize, db.opts.BloomBitsPerKey)
	if err != nil {
		return err
	}
	meta := tableMeta{
		ID:      id,
		File:    file,
		MinKey:  append([]byte(nil), s.minKey...),
		MaxKey:  append([]byte(nil), s.maxKey...),
		Size:    s.size,
		Entries: s.entries,
	}
	db.levels[0] = append(db.levels[0], s)
	db.metas[0] = append(db.metas[0], meta)
	if err := db.saveManifestLocked(); err != nil {
		db.levels[0] = db.levels[0][:len(db.levels[0])-1]
		db.metas[0] = db.metas[0][:len(db.metas[0])-1]
		os.Remove(path)
		return err
	}
	if err := db.wal.Truncate(0); err != nil {
		return err
	}
	if _, err := db.wal.Seek(0, io.SeekStart); err != nil {
		return err
	}
	db.active = newMemTable()
	return nil
}

// Compact runs one round of leveled compaction: L0 into L1, and L1 into L2
// when L1 exceeds Level1MaxBytes.
func (db *DB) Compact() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if len(db.levels[0]) > 0 {
		if err := db.compactLevelsLocked(0, 1); err != nil {
			return err
		}
	}
	var l1bytes int64
	for _, m := range db.metas[1] {
		l1bytes += m.Size
	}
	if len(db.levels[1]) > 0 && l1bytes > db.opts.Level1MaxBytes {
		if err := db.compactLevelsLocked(1, 2); err != nil {
			return err
		}
	}
	return nil
}

// CompactAll pushes all data down to the bottom level.
func (db *DB) CompactAll() error {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if len(db.levels[0]) > 0 {
		if err := db.compactLevelsLocked(0, 1); err != nil {
			return err
		}
	}
	if len(db.levels[1]) > 0 {
		if err := db.compactLevelsLocked(1, 2); err != nil {
			return err
		}
	}
	return nil
}

func (db *DB) minSnapshotSeqLocked() uint64 {
	if len(db.snapshots) == 0 {
		return math.MaxUint64
	}
	var min uint64 = math.MaxUint64
	for s := range db.snapshots {
		if s.seq < min {
			min = s.seq
		}
	}
	return min
}

// Get returns the latest value for key.
func (db *DB) Get(key []byte) ([]byte, bool, error) {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return nil, false, ErrClosed
	}
	return db.getLocked(key, db.lastSeq)
}

func (db *DB) getLocked(key []byte, readSeq uint64) ([]byte, bool, error) {
	var best entry
	found := false
	if e, ok := db.active.get(key, readSeq); ok {
		best = e
		found = true
	}
	for lvl := 0; lvl < numLevels; lvl++ {
		for _, t := range db.levels[lvl] {
			e, ok, err := t.get(key, readSeq)
			if err != nil {
				return nil, false, err
			}
			if ok && (!found || e.seq > best.seq) {
				best = e
				found = true
			}
		}
	}
	if !found || best.isDelete() {
		return nil, false, nil
	}
	return append([]byte(nil), best.val...), true, nil
}

// visibleEntriesLocked returns every live key visible at readSeq, sorted.
func (db *DB) visibleEntriesLocked(readSeq uint64) ([]entry, error) {
	best := make(map[string]entry)
	consider := func(e entry) {
		if e.seq > readSeq {
			return
		}
		k := string(e.key)
		if cur, ok := best[k]; !ok || e.seq > cur.seq {
			best[k] = e
		}
	}
	if db.active != nil {
		for _, vs := range db.active.versions {
			for _, e := range vs {
				consider(e)
			}
		}
	}
	for lvl := 0; lvl < numLevels; lvl++ {
		for _, t := range db.levels[lvl] {
			es, err := t.allEntries()
			if err != nil {
				return nil, err
			}
			for _, e := range es {
				consider(e)
			}
		}
	}
	keys := make([]string, 0, len(best))
	for k, e := range best {
		if e.isDelete() {
			continue
		}
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]entry, 0, len(keys))
	for _, k := range keys {
		e := best[k]
		out = append(out, entry{
			key:  []byte(k),
			val:  append([]byte(nil), e.val...),
			seq:  e.seq,
			kind: kindPut,
		})
	}
	return out, nil
}

// NewIterator returns an iterator over the latest visible state.
func (db *DB) NewIterator() Iterator {
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return newSliceIterator(nil)
	}
	entries, err := db.visibleEntriesLocked(db.lastSeq)
	if err != nil {
		return newSliceIterator(nil)
	}
	return newSliceIterator(entries)
}

// Stats reports current DB statistics.
func (db *DB) Stats() Stats {
	db.mu.Lock()
	defer db.mu.Unlock()
	st := Stats{
		LevelTables:     make([]int, numLevels),
		LevelBytes:      make([]int64, numLevels),
		MemTableEntries: 0,
		LastSeq:         db.lastSeq,
	}
	if db.active != nil {
		for _, vs := range db.active.versions {
			st.MemTableEntries += len(vs)
		}
	}
	for lvl := 0; lvl < numLevels; lvl++ {
		st.LevelTables[lvl] = len(db.levels[lvl])
		for _, m := range db.metas[lvl] {
			st.LevelBytes[lvl] += m.Size
		}
	}
	return st
}

// TableInfos lists all live SSTables.
func (db *DB) TableInfos() []TableInfo {
	db.mu.Lock()
	defer db.mu.Unlock()
	var out []TableInfo
	for lvl := 0; lvl < numLevels; lvl++ {
		for _, m := range db.metas[lvl] {
			out = append(out, TableInfo{
				Level:   lvl,
				File:    m.File,
				MinKey:  append([]byte(nil), m.MinKey...),
				MaxKey:  append([]byte(nil), m.MaxKey...),
				Size:    m.Size,
				Entries: m.Entries,
			})
		}
	}
	return out
}

// Snapshot is a stable read view at a sequence number.
type Snapshot struct {
	db     *DB
	seq    uint64
	closed bool
}

// Snapshot creates a new read snapshot at the current sequence.
func (db *DB) Snapshot() *Snapshot {
	db.mu.Lock()
	defer db.mu.Unlock()
	s := &Snapshot{db: db, seq: db.lastSeq}
	if db.snapshots == nil {
		db.snapshots = map[*Snapshot]struct{}{}
	}
	db.snapshots[s] = struct{}{}
	return s
}

// Close releases the snapshot.
func (s *Snapshot) Close() {
	if s == nil || s.db == nil {
		return
	}
	db := s.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	delete(db.snapshots, s)
}

// Get returns the value of key as of the snapshot sequence.
func (s *Snapshot) Get(key []byte) ([]byte, bool, error) {
	if s == nil || s.db == nil {
		return nil, false, ErrClosed
	}
	db := s.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if s.closed || db.closed {
		return nil, false, ErrClosed
	}
	return db.getLocked(key, s.seq)
}

// NewIterator returns an iterator over the snapshot's visible state.
func (s *Snapshot) NewIterator() Iterator {
	if s == nil || s.db == nil {
		return newSliceIterator(nil)
	}
	db := s.db
	db.mu.Lock()
	defer db.mu.Unlock()
	if s.closed || db.closed {
		return newSliceIterator(nil)
	}
	entries, err := db.visibleEntriesLocked(s.seq)
	if err != nil {
		return newSliceIterator(nil)
	}
	return newSliceIterator(entries)
}

// CompareKeys is a convenience for callers that want byte-wise key comparison.
func CompareKeys(a, b []byte) int { return bytes.Compare(a, b) }
''',
    'sstable.go': r'''package lsmkv

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"sort"
)

const (
	sstMagic      = "LSMVSST1"
	sstFooterSize = 40 // 28 field bytes + 4 crc + 8 magic
)

type blockIndex struct {
	firstKey []byte
	offset   int64 // payload offset within the file
	length   int   // payload length
}

type sstable struct {
	path    string
	minKey  []byte
	maxKey  []byte
	size    int64
	entries int
	bloom   *BloomFilter
	index   []blockIndex
	data    []byte
}

func writeBlock(buf *bytes.Buffer, payload []byte) {
	var u [4]byte
	binary.LittleEndian.PutUint32(u[:], uint32(len(payload)))
	buf.Write(u[:])
	buf.Write(payload)
	binary.LittleEndian.PutUint32(u[:], crc32.ChecksumIEEE(payload))
	buf.Write(u[:])
}

func readBlockAt(raw []byte, pos, limit int) ([]byte, int, error) {
	if pos < 0 || pos+4 > limit {
		return nil, 0, errors.New("truncated block header")
	}
	n := int(binary.LittleEndian.Uint32(raw[pos : pos+4]))
	if n < 0 || pos+4+n+4 > limit {
		return nil, 0, errors.New("truncated block payload")
	}
	payload := raw[pos+4 : pos+4+n]
	want := binary.LittleEndian.Uint32(raw[pos+4+n : pos+4+n+4])
	if crc32.ChecksumIEEE(payload) != want {
		return nil, 0, errors.New("block checksum mismatch")
	}
	return payload, pos + 4 + n + 4, nil
}

// writeSSTable writes entries (sorted by key asc, seq desc; a key's versions are
// never split across blocks) atomically and returns the opened table.
func writeSSTable(path string, entries []entry, blockSize, bloomBitsPerKey int) (*sstable, error) {
	if len(entries) == 0 {
		return nil, errors.New("lsmkv: refusing to write empty sstable")
	}
	if blockSize < 64 {
		blockSize = 64
	}
	var buf bytes.Buffer
	buf.WriteString(sstMagic)

	blocks := make([]blockIndex, 0, 4)
	var cur []byte
	var curFirst []byte
	var lastKey []byte
	flushBlock := func() {
		if len(cur) == 0 {
			return
		}
		off := int64(buf.Len() + 4)
		writeBlock(&buf, cur)
		blocks = append(blocks, blockIndex{firstKey: curFirst, offset: off, length: len(cur)})
		cur = nil
		curFirst = nil
	}

	keys := make([][]byte, 0, len(entries))
	for _, e := range entries {
		enc := encodeEntry(e)
		if len(cur) > 0 && len(cur)+len(enc) > blockSize && !bytes.Equal(lastKey, e.key) {
			flushBlock()
		}
		if len(cur) == 0 {
			curFirst = append([]byte(nil), e.key...)
		}
		cur = append(cur, enc...)
		lastKey = e.key
		keys = append(keys, e.key)
	}
	flushBlock()

	bloom := NewBloomFilter(bloomBitsPerKey, keys)
	bloomBytes := bloom.Encode()
	bloomOff := int64(buf.Len() + 4)
	writeBlock(&buf, bloomBytes)

	var idx bytes.Buffer
	var u4 [4]byte
	var u8 [8]byte
	binary.LittleEndian.PutUint32(u4[:], uint32(len(blocks)))
	idx.Write(u4[:])
	for _, b := range blocks {
		binary.LittleEndian.PutUint32(u4[:], uint32(len(b.firstKey)))
		idx.Write(u4[:])
		idx.Write(b.firstKey)
		binary.LittleEndian.PutUint64(u8[:], uint64(b.offset))
		idx.Write(u8[:])
		binary.LittleEndian.PutUint32(u4[:], uint32(b.length))
		idx.Write(u4[:])
	}
	idxBytes := idx.Bytes()
	idxOff := int64(buf.Len() + 4)
	writeBlock(&buf, idxBytes)

	var foot [28]byte
	binary.LittleEndian.PutUint64(foot[0:8], uint64(idxOff))
	binary.LittleEndian.PutUint32(foot[8:12], uint32(len(idxBytes)))
	binary.LittleEndian.PutUint64(foot[12:20], uint64(bloomOff))
	binary.LittleEndian.PutUint32(foot[20:24], uint32(len(bloomBytes)))
	binary.LittleEndian.PutUint32(foot[24:28], uint32(len(blocks)))
	buf.Write(foot[:])
	var crc [4]byte
	binary.LittleEndian.PutUint32(crc[:], crc32.ChecksumIEEE(foot[:]))
	buf.Write(crc[:])
	buf.WriteString(sstMagic)

	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, buf.Bytes(), 0o644); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return nil, err
	}
	return openSSTable(path)
}

func openSSTable(path string) (*sstable, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < 8+sstFooterSize {
		return nil, fmt.Errorf("lsmkv: sstable %s: truncated", path)
	}
	if string(raw[:8]) != sstMagic {
		return nil, fmt.Errorf("lsmkv: sstable %s: bad header magic", path)
	}
	foot := raw[len(raw)-sstFooterSize:]
	if string(foot[sstFooterSize-8:]) != sstMagic {
		return nil, fmt.Errorf("lsmkv: sstable %s: bad footer magic", path)
	}
	if crc32.ChecksumIEEE(foot[:28]) != binary.LittleEndian.Uint32(foot[28:32]) {
		return nil, fmt.Errorf("lsmkv: sstable %s: footer checksum mismatch", path)
	}
	indexOffset := binary.LittleEndian.Uint64(foot[0:8])
	indexLen := int(binary.LittleEndian.Uint32(foot[8:12]))
	bloomOffset := binary.LittleEndian.Uint64(foot[12:20])
	bloomLen := int(binary.LittleEndian.Uint32(foot[20:24]))
	blockCount := int(binary.LittleEndian.Uint32(foot[24:28]))
	dataEnd := len(raw) - sstFooterSize

	pos := 8
	blocks := make([]blockIndex, 0, blockCount)
	var minKey, maxKey []byte
	entryCount := 0
	for bi := 0; bi < blockCount; bi++ {
		payload, next, berr := readBlockAt(raw, pos, dataEnd)
		if berr != nil {
			return nil, fmt.Errorf("lsmkv: sstable %s: data block %d: %w", path, bi, berr)
		}
		if len(payload) == 0 {
			return nil, fmt.Errorf("lsmkv: sstable %s: empty data block %d", path, bi)
		}
		off := 0
		var blockFirst []byte
		for off < len(payload) {
			e, n, derr := decodeEntry(payload[off:])
			if derr != nil {
				return nil, fmt.Errorf("lsmkv: sstable %s: block %d: %w", path, bi, derr)
			}
			if blockFirst == nil {
				blockFirst = append([]byte(nil), e.key...)
			}
			if minKey == nil {
				minKey = append([]byte(nil), e.key...)
			}
			maxKey = append([]byte(nil), e.key...)
			entryCount++
			off += n
		}
		blocks = append(blocks, blockIndex{firstKey: blockFirst, offset: int64(pos + 4), length: len(payload)})
		pos = next
	}

	if uint64(pos+4) != bloomOffset {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom offset mismatch", path)
	}
	bloomPayload, next, berr := readBlockAt(raw, pos, dataEnd)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom block: %w", path, berr)
	}
	if len(bloomPayload) != bloomLen {
		return nil, fmt.Errorf("lsmkv: sstable %s: bloom length mismatch", path)
	}
	bloom, berr := DecodeBloomFilter(bloomPayload)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: %w", path, berr)
	}
	pos = next

	if uint64(pos+4) != indexOffset {
		return nil, fmt.Errorf("lsmkv: sstable %s: index offset mismatch", path)
	}
	idxPayload, next, berr := readBlockAt(raw, pos, dataEnd)
	if berr != nil {
		return nil, fmt.Errorf("lsmkv: sstable %s: index block: %w", path, berr)
	}
	if len(idxPayload) != indexLen {
		return nil, fmt.Errorf("lsmkv: sstable %s: index length mismatch", path)
	}
	if next != dataEnd {
		return nil, fmt.Errorf("lsmkv: sstable %s: trailing bytes before footer", path)
	}
	if len(idxPayload) < 4 {
		return nil, fmt.Errorf("lsmkv: sstable %s: short index", path)
	}
	count := int(binary.LittleEndian.Uint32(idxPayload[0:4]))
	if count != blockCount {
		return nil, fmt.Errorf("lsmkv: sstable %s: index block count mismatch", path)
	}
	off := 4
	for i := 0; i < count; i++ {
		if off+4 > len(idxPayload) {
			return nil, fmt.Errorf("lsmkv: sstable %s: truncated index", path)
		}
		klen := int(binary.LittleEndian.Uint32(idxPayload[off : off+4]))
		off += 4
		if off+klen+12 > len(idxPayload) {
			return nil, fmt.Errorf("lsmkv: sstable %s: truncated index entry", path)
		}
		fk := idxPayload[off : off+klen]
		off += klen
		boff := binary.LittleEndian.Uint64(idxPayload[off : off+8])
		off += 8
		blen := int(binary.LittleEndian.Uint32(idxPayload[off : off+4]))
		off += 4
		if int64(boff) != blocks[i].offset || blen != blocks[i].length || !bytes.Equal(fk, blocks[i].firstKey) {
			return nil, fmt.Errorf("lsmkv: sstable %s: index entry %d mismatch", path, i)
		}
	}
	if off != len(idxPayload) {
		return nil, fmt.Errorf("lsmkv: sstable %s: trailing index bytes", path)
	}
	return &sstable{
		path:    path,
		minKey:  minKey,
		maxKey:  maxKey,
		size:    int64(len(raw)),
		entries: entryCount,
		bloom:   bloom,
		index:   blocks,
		data:    raw,
	}, nil
}

func (s *sstable) blockPayload(b blockIndex) ([]byte, error) {
	start := int(b.offset)
	end := start + b.length
	if start < 0 || end+4 > len(s.data)-sstFooterSize {
		return nil, fmt.Errorf("lsmkv: sstable %s: block out of bounds", s.path)
	}
	payload := s.data[start:end]
	want := binary.LittleEndian.Uint32(s.data[end : end+4])
	if crc32.ChecksumIEEE(payload) != want {
		return nil, fmt.Errorf("lsmkv: sstable %s: block checksum mismatch", s.path)
	}
	return payload, nil
}

// get returns the newest version of key with seq <= readSeq.
func (s *sstable) get(key []byte, readSeq uint64) (entry, bool, error) {
	if s.bloom != nil && !s.bloom.MayContain(key) {
		return entry{}, false, nil
	}
	if len(s.index) == 0 {
		return entry{}, false, nil
	}
	idx := sort.Search(len(s.index), func(i int) bool {
		return bytes.Compare(s.index[i].firstKey, key) > 0
	}) - 1
	if idx < 0 || idx >= len(s.index) {
		return entry{}, false, nil
	}
	payload, err := s.blockPayload(s.index[idx])
	if err != nil {
		return entry{}, false, err
	}
	off := 0
	for off < len(payload) {
		e, n, derr := decodeEntry(payload[off:])
		if derr != nil {
			return entry{}, false, derr
		}
		off += n
		cmp := bytes.Compare(e.key, key)
		if cmp == 0 && e.seq <= readSeq {
			return e, true, nil
		}
		if cmp > 0 {
			break
		}
	}
	return entry{}, false, nil
}

func (s *sstable) allEntries() ([]entry, error) {
	out := make([]entry, 0, s.entries)
	for _, b := range s.index {
		payload, err := s.blockPayload(b)
		if err != nil {
			return nil, err
		}
		off := 0
		for off < len(payload) {
			e, n, derr := decodeEntry(payload[off:])
			if derr != nil {
				return nil, derr
			}
			out = append(out, e)
			off += n
		}
	}
	return out, nil
}
''',
    'wal.go': r'''package lsmkv

import (
	"encoding/binary"
	"hash/crc32"
	"io"
	"os"
)

// appendWAL writes one record: [u32 payloadLen][u32 crc32(payload)][payload].
func appendWAL(f *os.File, e entry) error {
	payload := encodeEntry(e)
	rec := make([]byte, 8+len(payload))
	binary.LittleEndian.PutUint32(rec[0:4], uint32(len(payload)))
	binary.LittleEndian.PutUint32(rec[4:8], crc32.ChecksumIEEE(payload))
	copy(rec[8:], payload)
	_, err := f.Write(rec)
	return err
}

// replayWALFile reads all valid records from the start of f. A torn or corrupt
// record at the tail stops replay and is reported through validLen so the caller
// can truncate the log cleanly.
func replayWALFile(f *os.File) ([]entry, int64, error) {
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, 0, err
	}
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, 0, err
	}
	entries := make([]entry, 0)
	pos := 0
	for pos < len(data) {
		if len(data)-pos < 8 {
			break
		}
		plen := int(binary.LittleEndian.Uint32(data[pos : pos+4]))
		crc := binary.LittleEndian.Uint32(data[pos+4 : pos+8])
		if plen < 0 || plen > len(data)-pos-8 {
			break
		}
		payload := data[pos+8 : pos+8+plen]
		if crc32.ChecksumIEEE(payload) != crc {
			break
		}
		e, n, derr := decodeEntry(payload)
		if derr != nil || n != len(payload) {
			break
		}
		entries = append(entries, e)
		pos += 8 + plen
	}
	return entries, int64(pos), nil
}
''',
}


_T4_HIDDEN = r'''package lsmkv_test

import (
	"bytes"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"

	"lsmkv"
)

func openOpts(t *testing.T, dir string, mod func(*lsmkv.Options)) *lsmkv.DB {
	t.Helper()
	opts := lsmkv.Options{
		Dir:             dir,
		MemTableBytes:   1 << 20,
		Level1MaxBytes:  1024,
		TargetFileBytes: 512,
		BlockSize:       128,
		BloomBitsPerKey: 10,
	}
	if mod != nil {
		mod(&opts)
	}
	db, err := lsmkv.Open(opts)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	return db
}

type kv struct{ k, v string }

func scanAll(t *testing.T, it lsmkv.Iterator) []kv {
	t.Helper()
	it.Seek(nil)
	var out []kv
	prev := ""
	seen := false
	for it.Valid() {
		k := string(it.Key())
		if seen && k <= prev {
			t.Fatalf("iterator keys not strictly increasing: %q after %q", k, prev)
		}
		prev = k
		seen = true
		out = append(out, kv{k, string(it.Value())})
		it.Next()
	}
	return out
}

func modelList(m map[string]string) []kv {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]kv, 0, len(keys))
	for _, k := range keys {
		out = append(out, kv{k, m[k]})
	}
	return out
}

func assertEqualKVs(t *testing.T, label string, got, want []kv) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length got %d want %d\ngot=%v\nwant=%v", label, len(got), len(want), got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d]: got %v want %v", label, i, got[i], want[i])
		}
	}
}

func assertModel(t *testing.T, label string, db *lsmkv.DB, m map[string]string) {
	t.Helper()
	want := modelList(m)
	got := scanAll(t, db.NewIterator())
	assertEqualKVs(t, label+" scan", got, want)
	// Spot-check every key plus a few absent keys.
	for _, e := range want {
		v, ok, err := db.Get([]byte(e.k))
		if err != nil {
			t.Fatalf("%s get %q: %v", label, e.k, err)
		}
		if !ok || string(v) != e.v {
			t.Fatalf("%s get %q: got (%q,%v) want %q", label, e.k, v, ok, e.v)
		}
	}
	for i := 0; i < 5; i++ {
		k := fmt.Sprintf("missing-%d", i)
		if _, ok, err := db.Get([]byte(k)); err != nil || ok {
			t.Fatalf("%s absent key %q: ok=%v err=%v", label, k, ok, err)
		}
	}
}

func assertSnapshotModel(t *testing.T, label string, snap *lsmkv.Snapshot, m map[string]string) {
	t.Helper()
	want := modelList(m)
	got := scanAll(t, snap.NewIterator())
	assertEqualKVs(t, label+" snap scan", got, want)
	for _, e := range want {
		v, ok, err := snap.Get([]byte(e.k))
		if err != nil || !ok || string(v) != e.v {
			t.Fatalf("%s snap get %q: got (%q,%v,%v) want %q", label, e.k, v, ok, err, e.v)
		}
	}
	if _, ok, err := snap.Get([]byte("never-written-key")); err != nil || ok {
		t.Fatalf("%s snap absent: ok=%v err=%v", label, ok, err)
	}
}

func TestHidden_model_basic(t *testing.T) {
	dir := t.TempDir()
	db := openOpts(t, dir, func(o *lsmkv.Options) {
		o.MemTableBytes = 700
		o.Level1MaxBytes = 1500
		o.TargetFileBytes = 600
		o.BlockSize = 128
	})
	rng := rand.New(rand.NewSource(42))
	model := map[string]string{}
	valSeq := 0
	const numKeys = 30
	for op := 0; op < 500; op++ {
		k := fmt.Sprintf("key-%02d", rng.Intn(numKeys))
		switch r := rng.Intn(100); {
		case r < 60:
			valSeq++
			val := fmt.Sprintf("value-%03d-%d", valSeq, rng.Intn(1000))
			if err := db.Put([]byte(k), []byte(val)); err != nil {
				t.Fatalf("op %d put: %v", op, err)
			}
			model[k] = val
		case r < 80:
			if err := db.Delete([]byte(k)); err != nil {
				t.Fatalf("op %d delete: %v", op, err)
			}
			delete(model, k)
		default:
			v, ok, err := db.Get([]byte(k))
			if err != nil {
				t.Fatalf("op %d get: %v", op, err)
			}
			want, wantOK := model[k]
			if ok != wantOK || (ok && string(v) != want) {
				t.Fatalf("op %d get %q: got (%q,%v) want (%q,%v)", op, k, v, ok, want, wantOK)
			}
		}
		if op%53 == 0 {
			if err := db.Flush(); err != nil {
				t.Fatalf("op %d flush: %v", op, err)
			}
		}
		if op%97 == 0 {
			if err := db.Compact(); err != nil {
				t.Fatalf("op %d compact: %v", op, err)
			}
		}
		if op%71 == 0 {
			assertModel(t, fmt.Sprintf("op%d", op), db, model)
		}
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	assertModel(t, "final", db, model)
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	assertModel(t, "final-compactall", db, model)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openOpts(t, dir, func(o *lsmkv.Options) {
		o.MemTableBytes = 700
		o.Level1MaxBytes = 1500
		o.TargetFileBytes = 600
		o.BlockSize = 128
	})
	defer db.Close()
	assertModel(t, "reopened", db, model)
}

func TestHidden_snapshots(t *testing.T) {
	dir := t.TempDir()
	db := openOpts(t, dir, func(o *lsmkv.Options) {
		o.Level1MaxBytes = 400
		o.TargetFileBytes = 256
		o.BlockSize = 96
	})
	put := func(k, v string) {
		t.Helper()
		if err := db.Put([]byte(k), []byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	del := func(k string) {
		t.Helper()
		if err := db.Delete([]byte(k)); err != nil {
			t.Fatal(err)
		}
	}
	put("k1", "a1")
	put("k2", "a2")
	put("k3", "a3")
	m1 := map[string]string{"k1": "a1", "k2": "a2", "k3": "a3"}
	snap1 := db.Snapshot()
	assertSnapshotModel(t, "s1-initial", snap1, m1)

	put("k1", "b1")
	del("k2")
	put("k4", "b4")
	m2 := map[string]string{"k1": "b1", "k3": "a3", "k4": "b4"}
	snap2 := db.Snapshot()
	assertSnapshotModel(t, "s1-after-writes", snap1, m1)
	assertSnapshotModel(t, "s2", snap2, m2)

	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	assertSnapshotModel(t, "s1-after-flush", snap1, m1)
	assertSnapshotModel(t, "s2-after-flush", snap2, m2)

	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	assertSnapshotModel(t, "s1-after-compact", snap1, m1)
	assertSnapshotModel(t, "s2-after-compact", snap2, m2)

	// Force multiple levels with more writes and compactions while snapshots live.
	for i := 0; i < 40; i++ {
		put(fmt.Sprintf("k%02d", i), fmt.Sprintf("gen-c-%02d", i))
	}
	put("k1", "c1")
	del("k3")
	m3 := map[string]string{"k1": "c1", "k4": "b4"}
	for i := 0; i < 40; i++ {
		m3[fmt.Sprintf("k%02d", i)] = fmt.Sprintf("gen-c-%02d", i)
	}
	// k3 was deleted above, so s3 reflects the delete.
	delete(m3, "k3")
	snap3 := db.Snapshot()
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	put("k1", "d1")
	del("k4")
	put("k99", "new99")
	m4 := map[string]string{}
	for k, v := range m3 {
		m4[k] = v
	}
	m4["k1"] = "d1"
	delete(m4, "k4")
	m4["k99"] = "new99"
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	assertSnapshotModel(t, "s1-late", snap1, m1)
	assertSnapshotModel(t, "s2-late", snap2, m2)
	assertSnapshotModel(t, "s3-late", snap3, m3)
	snap4 := db.Snapshot()
	assertSnapshotModel(t, "s4-late", snap4, m4)
	assertModel(t, "current", db, m4)

	snap1.Close()
	snap2.Close()
	snap3.Close()
	snap4.Close()
	put("k100", "after-close")
	m5 := map[string]string{}
	for k, v := range m4 {
		m5[k] = v
	}
	m5["k100"] = "after-close"
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	assertModel(t, "after-close-current", db, m5)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openOpts(t, dir, func(o *lsmkv.Options) {
		o.Level1MaxBytes = 400
		o.TargetFileBytes = 256
		o.BlockSize = 96
	})
	defer db.Close()
	assertModel(t, "reopened", db, m5)
}

func TestHidden_tombstone_resurrection(t *testing.T) {
	dir := t.TempDir()
	db := openOpts(t, dir, func(o *lsmkv.Options) {
		o.Level1MaxBytes = 1 << 20
	})
	if err := db.Put([]byte("ghost"), []byte("old")); err != nil {
		t.Fatal(err)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("ghost")); err != nil || !ok || string(v) != "old" {
		t.Fatalf("ghost setup: %q %v %v", v, ok, err)
	}
	// Delete and flush only to L0, then compact into non-bottommost L1.
	if err := db.Delete([]byte("ghost")); err != nil {
		t.Fatal(err)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("ghost")); err != nil || ok {
		t.Fatalf("tombstone resurrection in memory: got (%q,%v,%v), want not found", v, ok, err)
	}
	// Additional L0 files and compactions must not resurrect it.
	for i := 0; i < 10; i++ {
		if err := db.Put([]byte(fmt.Sprintf("filler-%d", i)), []byte("x")); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("ghost")); err != nil || ok {
		t.Fatalf("tombstone resurrection after more compaction: got (%q,%v,%v)", v, ok, err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openOpts(t, dir, func(o *lsmkv.Options) { o.Level1MaxBytes = 1 << 20 })
	if v, ok, err := db.Get([]byte("ghost")); err != nil || ok {
		t.Fatalf("tombstone resurrection after reopen: got (%q,%v,%v)", v, ok, err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("ghost")); err != nil || ok {
		t.Fatalf("ghost after bottom compaction: got (%q,%v,%v)", v, ok, err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openOpts(t, dir, func(o *lsmkv.Options) { o.Level1MaxBytes = 1 << 20 })
	defer db.Close()
	if v, ok, err := db.Get([]byte("ghost")); err != nil || ok {
		t.Fatalf("ghost after final reopen: got (%q,%v,%v)", v, ok, err)
	}
	if err := db.Put([]byte("ghost"), []byte("new")); err != nil {
		t.Fatal(err)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	if v, ok, err := db.Get([]byte("ghost")); err != nil || !ok || string(v) != "new" {
		t.Fatalf("ghost re-put: got (%q,%v,%v)", v, ok, err)
	}
}

func checkNonOverlapping(t *testing.T, infos []lsmkv.TableInfo, level int) []lsmkv.TableInfo {
	t.Helper()
	var tabs []lsmkv.TableInfo
	for _, ti := range infos {
		if ti.Level == level {
			tabs = append(tabs, ti)
		}
	}
	sort.Slice(tabs, func(i, j int) bool { return bytes.Compare(tabs[i].MinKey, tabs[j].MinKey) < 0 })
	for i := 0; i < len(tabs); i++ {
		if tabs[i].Entries <= 0 || len(tabs[i].MinKey) == 0 || len(tabs[i].MaxKey) == 0 {
			t.Fatalf("level %d table %s has empty metadata", level, tabs[i].File)
		}
		if i > 0 && bytes.Compare(tabs[i-1].MaxKey, tabs[i].MinKey) >= 0 {
			t.Fatalf("level %d tables overlap: %s max=%q vs %s min=%q",
				level, tabs[i-1].File, tabs[i-1].MaxKey, tabs[i].File, tabs[i].MinKey)
		}
	}
	return tabs
}

func TestHidden_leveled_layout(t *testing.T) {
	dir := t.TempDir()
	mod := func(o *lsmkv.Options) {
		o.Level1MaxBytes = 400
		o.TargetFileBytes = 300
		o.BlockSize = 128
	}
	db := openOpts(t, dir, mod)
	model := map[string]string{}
	for batch := 0; batch < 4; batch++ {
		for i := 0; i < 60; i++ {
			k := fmt.Sprintf("lk-%03d", batch*60+i)
			v := strings.Repeat("v", 12) + fmt.Sprintf("-%03d", batch*60+i)
			if err := db.Put([]byte(k), []byte(v)); err != nil {
				t.Fatal(err)
			}
			model[k] = v
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
		if err := db.Compact(); err != nil {
			t.Fatal(err)
		}
		infos := db.TableInfos()
		checkNonOverlapping(t, infos, 1)
		checkNonOverlapping(t, infos, 2)
		// Every live SSTable file on disk must be referenced by TableInfos.
		referenced := map[string]bool{}
		for _, ti := range infos {
			referenced[ti.File] = true
			if _, err := os.Stat(filepath.Join(dir, ti.File)); err != nil {
				t.Fatalf("manifest references missing table %s: %v", ti.File, err)
			}
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, de := range entries {
			if strings.HasSuffix(de.Name(), ".sst") && !referenced[de.Name()] {
				t.Fatalf("stale unreferenced sstable on disk: %s", de.Name())
			}
			if strings.HasSuffix(de.Name(), ".tmp") {
				t.Fatalf("leftover temp file after compaction: %s", de.Name())
			}
		}
	}
	infos := db.TableInfos()
	l1 := checkNonOverlapping(t, infos, 1)
	l2 := checkNonOverlapping(t, infos, 2)
	if len(l2) == 0 {
		t.Fatalf("expected data to reach bottom level L2, tables=%v", infos)
	}
	if len(l1)+len(l2) < 2 {
		t.Fatalf("expected multiple leveled tables, got L1=%d L2=%d", len(l1), len(l2))
	}
	if st := db.Stats(); st.LevelTables[0] != 0 {
		t.Fatalf("expected L0 empty after Compact, stats=%+v", st)
	}
	assertModel(t, "before-reopen", db, model)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	// Orphan files not referenced by the manifest must be ignored on open.
	os.WriteFile(filepath.Join(dir, "999999.sst"), []byte("garbage-orphan"), 0o644)
	os.WriteFile(filepath.Join(dir, "MANIFEST.tmp"), []byte("partial-garbage"), 0o644)
	db = openOpts(t, dir, mod)
	defer db.Close()
	infos2 := db.TableInfos()
	if len(infos2) != len(infos) {
		t.Fatalf("reopen table count %d != %d", len(infos2), len(infos))
	}
	checkNonOverlapping(t, infos2, 1)
	checkNonOverlapping(t, infos2, 2)
	assertModel(t, "after-reopen", db, model)
}

func TestHidden_bloom_filter(t *testing.T) {
	const n = 10000
	keys := make([][]byte, n)
	for i := 0; i < n; i++ {
		keys[i] = []byte(fmt.Sprintf("bloom-key-%06d", i))
	}
	bf := lsmkv.NewBloomFilter(10, keys)
	for i := 0; i < n; i++ {
		if !bf.MayContain(keys[i]) {
			t.Fatalf("false negative for %q", keys[i])
		}
	}
	const queries = 30000
	fp := 0
	for i := 0; i < queries; i++ {
		q := []byte(fmt.Sprintf("absent-key-%06d", i))
		if bf.MayContain(q) {
			fp++
		}
	}
	rate := float64(fp) / float64(queries)
	if rate >= 0.03 {
		t.Fatalf("bloom false-positive rate %.4f (fp=%d/%d) exceeds 3%%", rate, fp, queries)
	}
	enc := bf.Encode()
	dec, err := lsmkv.DecodeBloomFilter(enc)
	if err != nil {
		t.Fatalf("decode bloom: %v", err)
	}
	for i := 0; i < n; i++ {
		if !dec.MayContain(keys[i]) {
			t.Fatalf("decoded bloom false negative for %q", keys[i])
		}
	}
	fp2 := 0
	for i := 0; i < 5000; i++ {
		q := []byte(fmt.Sprintf("absent-key-%06d", i))
		if dec.MayContain(q) {
			fp2++
		}
	}
	if float64(fp2)/5000 >= 0.03 {
		t.Fatalf("decoded bloom false-positive rate %.4f exceeds 3%%", float64(fp2)/5000)
	}
	// Empty filter must not claim membership.
	empty := lsmkv.NewBloomFilter(10, nil)
	if empty.MayContain([]byte("anything")) {
		t.Fatalf("empty bloom filter reported membership")
	}
}

func TestHidden_iterator_merge(t *testing.T) {
	dir := t.TempDir()
	mod := func(o *lsmkv.Options) {
		o.Level1MaxBytes = 500
		o.TargetFileBytes = 400
		o.BlockSize = 128
	}
	db := openOpts(t, dir, mod)
	model := map[string]string{}
	for i := 0; i < 30; i++ {
		k := fmt.Sprintf("key-%02d", i)
		v := fmt.Sprintf("v1-%02d", i)
		db.Put([]byte(k), []byte(v))
		model[k] = v
	}
	for i := 0; i < 30; i += 2 {
		k := fmt.Sprintf("key-%02d", i)
		v := fmt.Sprintf("v2-%02d", i)
		db.Put([]byte(k), []byte(v))
		model[k] = v
	}
	for i := 0; i < 30; i += 5 {
		k := fmt.Sprintf("key-%02d", i)
		if err := db.Delete([]byte(k)); err != nil {
			t.Fatal(err)
		}
		delete(model, k)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	for i := 1; i < 30; i += 3 {
		k := fmt.Sprintf("key-%02d", i)
		v := fmt.Sprintf("v3-%02d", i)
		db.Put([]byte(k), []byte(v))
		model[k] = v
	}
	db.Put([]byte("key-new-a"), []byte("na"))
	db.Put([]byte("key-new-b"), []byte("nb"))
	model["key-new-a"] = "na"
	model["key-new-b"] = "nb"
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	// Snapshot before the last memtable mutations.
	snap := db.Snapshot()
	snapModel := map[string]string{}
	for k, v := range model {
		snapModel[k] = v
	}
	db.Put([]byte("key-00"), []byte("v4-00"))
	model["key-00"] = "v4-00"
	db.Delete([]byte("key-03"))
	delete(model, "key-03")
	db.Put([]byte("key-zz"), []byte("zz"))
	model["key-zz"] = "zz"

	got := scanAll(t, db.NewIterator())
	assertEqualKVs(t, "merged scan", got, modelList(model))
	assertSnapshotModel(t, "snap", snap, snapModel)
	snap.Close()

	it := db.NewIterator()
	it.Seek([]byte("key-10"))
	if !it.Valid() || string(it.Key()) < "key-10" {
		t.Fatalf("seek key-10 landed on invalid or too-small key")
	}
	var seeked []string
	for it.Valid() && len(seeked) < 4 {
		seeked = append(seeked, string(it.Key()))
		it.Next()
	}
	wantSeek := modelList(model)
	startIdx := sort.Search(len(wantSeek), func(i int) bool { return wantSeek[i].k >= "key-10" })
	for i, k := range seeked {
		if wantSeek[startIdx+i].k != k {
			t.Fatalf("seek sequence[%d]: got %q want %q", i, k, wantSeek[startIdx+i].k)
		}
	}
	it.Seek([]byte("zzzzzz"))
	if it.Valid() {
		t.Fatalf("seek past end should be invalid, got %q", it.Key())
	}
	it.Seek(nil)
	if !it.Valid() || string(it.Key()) != wantSeek[0].k {
		t.Fatalf("seek nil should land on first key %q", wantSeek[0].k)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	got2 := scanAll(t, db.NewIterator())
	assertEqualKVs(t, "compactall scan", got2, modelList(model))
}

func appendTorn(t *testing.T, path string, data []byte) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
}

func TestHidden_wal_torn_recovery(t *testing.T) {
	// Scenario A: valid WAL tail truncated mid-header / mid-payload.
	dir := t.TempDir()
	mod := func(o *lsmkv.Options) { o.Level1MaxBytes = 1 << 20 }
	db := openOpts(t, dir, mod)
	mustPut := func(db *lsmkv.DB, k, v string) {
		t.Helper()
		if err := db.Put([]byte(k), []byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	mustPut(db, "alpha", "1")
	mustPut(db, "beta", "2")
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	mustPut(db, "gamma", "3")
	mustPut(db, "delta", "4")
	if err := db.Delete([]byte("beta")); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	walPath := filepath.Join(dir, "wal.log")
	appendTorn(t, walPath, []byte{0x01, 0x02, 0x03}) // torn header
	appendTorn(t, walPath, []byte{0xff, 0x00, 0x00, 0x00, 1, 2, 3, 4, 5, 6, 7, 8}) // torn payload

	db = openOpts(t, dir, mod)
	check := func(db *lsmkv.DB, k, want string, present bool) {
		t.Helper()
		v, ok, err := db.Get([]byte(k))
		if err != nil {
			t.Fatalf("get %q: %v", k, err)
		}
		if ok != present || (present && string(v) != want) {
			t.Fatalf("get %q: got (%q,%v), want (%q,%v)", k, v, ok, want, present)
		}
	}
	check(db, "alpha", "1", true)
	check(db, "beta", "", false)
	check(db, "gamma", "3", true)
	check(db, "delta", "4", true)
	// Writes after recovery must work and survive another reopen.
	mustPut(db, "epsilon", "5")
	if err := db.Delete([]byte("alpha")); err != nil {
		t.Fatal(err)
	}
	// Simulate a second crash with a corrupt-CRC record appended at the tail.
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	appendTorn(t, walPath, []byte{24, 0, 0, 0, 0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24})
	db = openOpts(t, dir, mod)
	check(db, "alpha", "", false)
	check(db, "gamma", "3", true)
	check(db, "delta", "4", true)
	check(db, "epsilon", "5", true)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	// Reopen once more: the torn tails must have been truncated cleanly.
	db = openOpts(t, dir, mod)
	defer db.Close()
	check(db, "delta", "4", true)
	check(db, "epsilon", "5", true)

	// Scenario B: earlier WAL-only (unflushed) writes survive a torn tail.
	dir2 := t.TempDir()
	db2 := openOpts(t, dir2, mod)
	mustPut(db2, "one", "1")
	mustPut(db2, "two", "2")
	if err := db2.Close(); err != nil {
		t.Fatal(err)
	}
	appendTorn(t, filepath.Join(dir2, "wal.log"), []byte{99, 0, 0, 0, 0, 0, 0, 0, 0xaa, 0xbb})
	db2 = openOpts(t, dir2, mod)
	defer db2.Close()
	check(db2, "one", "1", true)
	check(db2, "two", "2", true)
}

func TestHidden_sstable_crc(t *testing.T) {
	dir := t.TempDir()
	db := openOpts(t, dir, func(o *lsmkv.Options) { o.Level1MaxBytes = 1 << 20 })
	markerVal := []byte("payload-marker-00042-abcdef-FLIPME")
	if err := db.Put([]byte("marker"), markerVal); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ {
		db.Put([]byte(fmt.Sprintf("pad-%02d", i)), []byte(fmt.Sprintf("pad-value-%02d", i)))
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := db.CompactAll(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	opts := lsmkv.Options{Dir: dir, MemTableBytes: 1 << 20, Level1MaxBytes: 1 << 20, TargetFileBytes: 512, BlockSize: 128}
	base, err := lsmkv.Open(opts)
	if err != nil {
		t.Fatalf("baseline reopen before corruption failed: %v", err)
	}
	base.Close()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	corrupted := false
	for _, de := range entries {
		if !strings.HasSuffix(de.Name(), ".sst") {
			continue
		}
		p := filepath.Join(dir, de.Name())
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		idx := bytes.Index(raw, markerVal)
		if idx < 0 {
			continue
		}
		raw[idx+len(markerVal)/2] ^= 0x01
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		corrupted = true
		break
	}
	if !corrupted {
		t.Fatalf("could not locate plaintext marker value in any sstable")
	}
	db2, err := lsmkv.Open(lsmkv.Options{Dir: dir, MemTableBytes: 1 << 20, Level1MaxBytes: 1 << 20, TargetFileBytes: 512, BlockSize: 128})
	if err != nil {
		return // detected corruption at open
	}
	defer db2.Close()
	v, ok, gerr := db2.Get([]byte("marker"))
	if gerr == nil {
		t.Fatalf("sstable corruption was not detected: Get returned (%q, %v, nil) without error", v, ok)
	}
}

func TestHidden_concurrent_race(t *testing.T) {
	dir := t.TempDir()
	db := openOpts(t, dir, func(o *lsmkv.Options) {
		o.MemTableBytes = 1024
		o.Level1MaxBytes = 1024
		o.TargetFileBytes = 512
		o.BlockSize = 128
	})
	var wg sync.WaitGroup
	errCh := make(chan error, 32)
	for w := 0; w < 3; w++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 80; i++ {
				k := []byte(fmt.Sprintf("w%d-k%02d", id, i%20))
				if i%7 == 0 {
					if err := db.Delete(k); err != nil {
						errCh <- err
						return
					}
				} else {
					v := []byte(fmt.Sprintf("w%d-v%d", id, i))
					if err := db.Put(k, v); err != nil {
						errCh <- err
						return
					}
				}
				if _, _, err := db.Get(k); err != nil {
					errCh <- err
					return
				}
				if i%10 == 0 {
					it := db.NewIterator()
					it.Seek([]byte("w"))
					for it.Valid() {
						it.Next()
					}
					_ = db.Stats()
					_ = db.TableInfos()
				}
				if i%13 == 0 {
					s := db.Snapshot()
					if _, _, err := s.Get([]byte("w0-k00")); err != nil {
						s.Close()
						errCh <- err
						return
					}
					it := s.NewIterator()
					it.Seek(nil)
					for it.Valid() {
						it.Next()
					}
					s.Close()
				}
			}
		}(w)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 20; i++ {
			if err := db.Flush(); err != nil {
				errCh <- err
				return
			}
			if err := db.Compact(); err != nil {
				errCh <- err
				return
			}
		}
	}()
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent op failed: %v", err)
		}
	}
	if err := db.Put([]byte("final-sentinel"), []byte("ok")); err != nil {
		t.Fatal(err)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	v, ok, err := db.Get([]byte("final-sentinel"))
	if err != nil || !ok || string(v) != "ok" {
		t.Fatalf("final sentinel: %q %v %v", v, ok, err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openOpts(t, dir, func(o *lsmkv.Options) {
		o.MemTableBytes = 1024
		o.Level1MaxBytes = 1024
		o.TargetFileBytes = 512
		o.BlockSize = 128
	})
	defer db.Close()
	v, ok, err = db.Get([]byte("final-sentinel"))
	if err != nil || !ok || string(v) != "ok" {
		t.Fatalf("final sentinel after reopen: %q %v %v", v, ok, err)
	}
}
'''


_T4_CHECKS: list[tuple[str, float | None]] = [
    ("model_basic", 4.0),
    ("snapshots", 3.0),
    ("tombstone_resurrection", 3.0),
    ("leveled_layout", 2.0),
    ("bloom_filter", 2.0),
    ("iterator_merge", 2.0),
    ("wal_torn_recovery", 2.0),
    ("sstable_crc", 1.0),
    ("concurrent_race", 1.0),
]


def _grade_t4(workdir: Path) -> list[CheckResult]:
    return grade_with_hidden_go(workdir, _T4_HIDDEN, _T4_CHECKS, timeout=90.0, race=True)



_T5_STARTER: dict[str, str] = {
    'ISSUE.md': r'''# crdtsync — RGA Text CRDT with Causal Buffering and Anti-Entropy Sync

`crdtsync` is a Go library (standard library only, module `crdtsync`) for a replicated
text editor: an RGA (Replicated Growable Array) sequence CRDT plus vector-clock delta
anti-entropy sync. Replicas edit concurrently, exchange operations over an unreliable
network (drops, duplicates, reordering, partitions), and must converge to byte-identical
text. The starter compiles and passes basic local editing, but its ordering, causal
delivery, delete handling, sync deltas and concurrency safety are broken. Fix the library
while keeping the exported API stable.

## API

- `Op`, `OpKind` (`OpInsert`, `OpDelete`): `ID` (`"<replica>:<seq>"`), `Replica`, `Seq`
  (per-replica 1-based sequence), `Lamport`, `Kind`, `AfterID` (insert anchor, `""` = head),
  `Char`, `TargetID` (delete target element ID), `Deps` (sender's `VectorClock` before the
  op).
- `NewReplica(id string) *Replica`; `(*Replica).ID`, `Insert(index int, ch rune) (Op, error)`,
  `Delete(index int) (Op, error)`, `Apply(op Op) bool`, `Text() string`, `Len() int`.
- `VectorClock`: `NewVectorClock`, `Clone`, `Get`, `Set`, `Tick`, `Merge`, `Equal`,
  `HappensBefore`, `Concurrent`, `Covers`, `SortedReplicas`.
- `Digest{Clock VectorClock}`; `(*Replica).Digest()`, `MissingOps(remote Digest) []Op`,
  `ApplyBatch(ops []Op) int`.
- `Message`, `SyncPair(a, b *Replica) (aToB, bToA int)`, `SyncAll(replicas []*Replica) int`.

## 1. RGA ordering and text semantics

Each inserted character is an element whose parent is the insert's `AfterID` (`""` is the
root). Siblings under the same parent are ordered **descending** by `(Lamport, ReplicaID)`,
with element `ID` as the final deterministic tie-breaker (larger first, i.e. closer to the
parent). The visible sequence is a pre-order DFS of the tree starting at the root: visit a
node (emit its rune unless it is tombstoned), then recursively visit its children in that
sorted order. This rule must be identical on every replica regardless of the order in
which operations arrive.

`Insert(index, ch)` inserts at visible position `index` (`0 <= index <= Len()`): the new
element's `AfterID` is the element ID of visible position `index-1`, or `""` for index 0.
`Delete(index)` tombstones the element at visible position `index` (`0 <= index < Len()`).
Out-of-range indices return an error and do not create an operation. Deleted elements stay
in the tree as tombstones so later inserts anchored at them remain positioned correctly;
deleting removes the character from `Text()` and shifts visible indices. Deletes are
remove-wins: applying any delete for an element hides it forever; a re-delivered insert for
that element must never resurrect it.

Local operations: each new operation takes the next per-replica `Seq` and `Lamport = local
Lamport + 1`; receiving a remote operation updates the local Lamport clock to at least the
remote op's Lamport so subsequent local ops are later. Local operations are applied
immediately and returned (with cloned `Deps`) for broadcasting.

## 2. Causal buffering and idempotency

An incoming operation can be applied only when all of its dependencies are satisfied:
its `Seq == vectorClock[Replica] + 1` (per-replica causal order), every entry in `Deps` is
covered by the local applied clock, and for inserts its `AfterID` element exists (or is
`""`), and for deletes its `TargetID` element exists. If a dependency is missing — out-of
-order delivery, an insert before its anchor, or a delete before its insert — the
operation must be **buffered**, not applied or dropped, and `Apply` must return `false`.
`Text()` must not reflect buffered operations. Whenever an operation is applied, drain all
buffered operations that became ready (repeating until no progress). A fresh replica
receiving a delete before its target insert, then receiving the insert, must ultimately
produce the same tombstoned state as in-order delivery.

Duplicates (an operation whose sequence is already covered by the applied clock, or a
re-delivered / re-applied op) are ignored and `Apply` returns `true`; duplicates must never
duplicate characters or resurrect deletions. `Apply` returns `true` once an operation is
applied or already known, and `false` only while it remains buffered. Invalid ops (missing
ID/replica/seq or unknown kind) are rejected (return `false`). `ApplyBatch` applies its
operations in causal order (sorted by `Replica`, then `Seq`), drains buffered work, and
returns the number of operations newly applied (duplicates and still-buffered ops are not
counted).

## 3. Vector clock and minimal anti-entropy delta

`VectorClock` semantics: `Tick` increments and returns the new value; `Set(rep, 0)` removes
the entry; `Merge` takes the component-wise **maximum**; `Clone` returns an independent
copy; `Equal` compares component-wise; `HappensBefore` is strict vector-clock order
(every component `<=`, at least one `<`); `Concurrent` is neither equal nor ordered;
`Covers(rep, seq)` reports `clock[rep] >= seq`.

`Digest()` returns an independent snapshot of the clock of **applied** operations.
`MissingOps(remote Digest)` must return exactly the applied operations that `remote` has
not covered (i.e. ops with `Seq > remote.Clock[Replica]` for their replica), sorted by
`Replica` then `Seq` — a minimal delta, never a full-state dump when the remote is already
partially synced. Applying it on the remote must be sufficient to advance the remote's
clock for those replicas.

`SyncPair(a, b)` performs one anti-entropy round-trip **per direction**: capture both
digests first, compute `a.MissingOps(db)` and `b.MissingOps(da)`, apply the first batch at
`b` and the second at `a`, and return the numbers newly applied at `b` (`aToB`) and at `a`
(`bToA`). One full pairwise pass over every pair of replicas, with one `SyncPair` per pair,
must heal any partition regardless of buffered operations and converge all replicas to
identical text and equal digest clocks. `SyncAll` repeats pairwise sync until stable.

## 4. Concurrency

All public methods on `*Replica` (`Insert`, `Delete`, `Apply`, `ApplyBatch`, `Text`, `Len`,
`Digest`, `MissingOps`, `ID`) must be safe for concurrent use by multiple goroutines.
Operation batches and syncs may run concurrently on the same replica; `go test -race`
must report no data races.

## Files

`clock.go`, `rga.go`, `sync.go`, `network.go`, `smoke_test.go`. Keep the exported API
stable. Run `go test ./...` and `go test -race ./...`. The hidden grader runs ordering and
tie-break tests, causal-buffering and delete-before-insert tests, minimal-delta sync tests,
a 40-seed chaos simulator (5 replicas, 250 concurrent edits, drops, duplicates, reordering,
partition/heal) checking byte-identical convergence and intention preservation, and
concurrent race tests.
''',
    'clock.go': r'''package crdtsync

import "sort"

// VectorClock maps replica IDs to the highest contiguous applied sequence.
type VectorClock map[string]uint64

// NewVectorClock returns an empty vector clock.
func NewVectorClock() VectorClock { return VectorClock{} }

// Clone returns an independent copy.
func (v VectorClock) Clone() VectorClock {
	out := make(VectorClock, len(v))
	for k, s := range v {
		out[k] = s
	}
	return out
}

// Get returns the sequence for replica (0 if absent).
func (v VectorClock) Get(replica string) uint64 { return v[replica] }

// Set stores a sequence; setting 0 removes the entry.
func (v VectorClock) Set(replica string, seq uint64) {
	if seq == 0 {
		delete(v, replica)
		return
	}
	v[replica] = seq
}

// Tick increments replica's sequence and returns the new value.
func (v VectorClock) Tick(replica string) uint64 {
	v[replica]++
	return v[replica]
}

// Merge combines two clocks.
func (v VectorClock) Merge(other VectorClock) {
	for k, s := range other {
		if cur, ok := v[k]; !ok || s < cur {
			v[k] = s
		}
	}
}

// Equal reports component-wise equality.
func (v VectorClock) Equal(other VectorClock) bool {
	for k, s := range v {
		if other[k] != s {
			return false
		}
	}
	for k, s := range other {
		if v[k] != s {
			return false
		}
	}
	return true
}

// HappensBefore reports whether v strictly happens before other.
func (v VectorClock) HappensBefore(other VectorClock) bool {
	less := false
	for k, s := range v {
		if s > other[k] {
			return false
		}
		if s < other[k] {
			less = true
		}
	}
	for k, s := range other {
		if s > v[k] {
			less = true
		}
	}
	return less
}

// Concurrent reports whether neither clock happens before the other.
func (v VectorClock) Concurrent(other VectorClock) bool {
	return !v.Equal(other) && !v.HappensBefore(other) && !other.HappensBefore(v)
}

// Covers reports whether sequence seq of replica is covered by v.
func (v VectorClock) Covers(replica string, seq uint64) bool {
	return v[replica] >= seq
}

// SortedReplicas returns the replica IDs present in the clock in sorted order.
func (v VectorClock) SortedReplicas() []string {
	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
''',
    'go.mod': r'''module crdtsync

go 1.21
''',
    'network.go': r'''package crdtsync

// Message is one anti-entropy delta payload.
type Message struct {
	From string
	Ops  []Op
}

// SyncPair performs one anti-entropy round-trip per direction between a and b:
// both digests are exchanged, each side sends its minimal missing delta, and
// both sides apply the received delta. It returns the number of operations
// newly applied at b (aToB) and at a (bToA).
func SyncPair(a, b *Replica) (aToB, bToA int) {
	opsAB := a.MissingOps(b.Digest())
	aToB = b.ApplyBatch(opsAB)
	return aToB, 0
}

// SyncAll runs pairwise anti-entropy across all replicas until all digests are
// equal, returning the total number of operations newly applied.
func SyncAll(replicas []*Replica) int {
	total := 0
	for round := 0; round < len(replicas)+2; round++ {
		progress := 0
		for i := 0; i < len(replicas); i++ {
			for j := i + 1; j < len(replicas); j++ {
				x, y := SyncPair(replicas[i], replicas[j])
				progress += x + y
			}
		}
		total += progress
		if progress == 0 {
			break
		}
	}
	return total
}
''',
    'rga.go': r'''package crdtsync

import (
	"fmt"
	"strings"
)

// OpKind identifies the kind of CRDT operation.
type OpKind uint8

const (
	// OpInsert inserts Char after AfterID (empty AfterID means the head).
	OpInsert OpKind = 1
	// OpDelete tombstones the element identified by TargetID.
	OpDelete OpKind = 2
)

// Op is one CRDT operation. ID is "<replica>:<seq>". Deps is the sender's
// vector clock at the time the operation was created (causal dependencies).
type Op struct {
	ID       string
	Replica  string
	Seq      uint64
	Lamport  uint64
	Kind     OpKind
	AfterID  string
	Char     rune
	TargetID string
	Deps     VectorClock
}

type rgaNode struct {
	id      string
	ch      rune
	lamport uint64
	replica string
	seq     uint64
	deleted bool
}

// Replica is an RGA text replica.
type Replica struct {
	id       string
	lamport  uint64
	clock    VectorClock
	nodes    map[string]*rgaNode
	children map[string][]string // parent id -> child ids in arrival order
	applied  []Op
}

// NewReplica creates an empty replica with the given unique ID.
func NewReplica(id string) *Replica {
	return &Replica{
		id:       id,
		clock:    NewVectorClock(),
		nodes:    map[string]*rgaNode{},
		children: map[string][]string{},
	}
}

// ID returns the replica ID.
func (r *Replica) ID() string { return r.id }

// Len returns the number of visible characters.
func (r *Replica) Len() int { return len(r.visibleIDsLocked()) }

// Text returns the current visible text.
func (r *Replica) Text() string {
	var b strings.Builder
	var visit func(id string)
	visit = func(id string) {
		n := r.nodes[id]
		if n == nil {
			return
		}
		if !n.deleted {
			b.WriteRune(n.ch)
		}
		for _, cid := range r.children[id] {
			visit(cid)
		}
	}
	for _, cid := range r.children[""] {
		visit(cid)
	}
	return b.String()
}

func (r *Replica) visibleIDsLocked() []string {
	out := make([]string, 0, len(r.nodes))
	var visit func(id string)
	visit = func(id string) {
		n := r.nodes[id]
		if n == nil {
			return
		}
		if !n.deleted {
			out = append(out, id)
		}
		for _, cid := range r.children[id] {
			visit(cid)
		}
	}
	for _, cid := range r.children[""] {
		visit(cid)
	}
	return out
}

func (r *Replica) allIDs() []string {
	out := make([]string, 0, len(r.nodes))
	var visit func(id string)
	visit = func(id string) {
		if n := r.nodes[id]; n != nil {
			out = append(out, id)
		}
		for _, cid := range r.children[id] {
			visit(cid)
		}
	}
	for _, cid := range r.children[""] {
		visit(cid)
	}
	return out
}

// Insert creates and applies a local insert of ch at visible position index.
func (r *Replica) Insert(index int, ch rune) (Op, error) {
	vis := r.visibleIDsLocked()
	if index < 0 || index > len(vis) {
		return Op{}, fmt.Errorf("crdtsync: insert index %d out of range [0,%d]", index, len(vis))
	}
	after := ""
	if index > 0 {
		after = vis[index-1]
	}
	seq := r.clock.Get(r.id) + 1
	op := Op{
		ID:      fmt.Sprintf("%s:%d", r.id, seq),
		Replica: r.id,
		Seq:     seq,
		Lamport: r.lamport + 1,
		Kind:    OpInsert,
		AfterID: after,
		Char:    ch,
		Deps:    r.clock.Clone(),
	}
	r.lamport = op.Lamport
	r.applySimple(op)
	return cloneOp(op), nil
}

// Delete creates and applies a local delete of the character at index.
func (r *Replica) Delete(index int) (Op, error) {
	ids := r.allIDs()
	if index < 0 || index >= len(ids) {
		return Op{}, fmt.Errorf("crdtsync: delete index %d out of range [0,%d)", index, len(ids))
	}
	seq := r.clock.Get(r.id) + 1
	op := Op{
		ID:       fmt.Sprintf("%s:%d", r.id, seq),
		Replica:  r.id,
		Seq:      seq,
		Lamport:  r.lamport + 1,
		Kind:     OpDelete,
		TargetID: ids[index],
		Deps:     r.clock.Clone(),
	}
	r.lamport = op.Lamport
	r.applySimple(op)
	return cloneOp(op), nil
}

func cloneOp(op Op) Op {
	if op.Deps != nil {
		op.Deps = op.Deps.Clone()
	}
	return op
}

func (r *Replica) applySimple(op Op) {
	if op.Lamport > r.lamport {
		r.lamport = op.Lamport
	}
	switch op.Kind {
	case OpInsert:
		parent := op.AfterID
		if parent != "" {
			if _, ok := r.nodes[parent]; !ok {
				parent = ""
			}
		}
		n := &rgaNode{
			id:      op.ID,
			ch:      op.Char,
			lamport: op.Lamport,
			replica: op.Replica,
			seq:     op.Seq,
		}
		r.nodes[op.ID] = n
		r.children[parent] = append(r.children[parent], op.ID)
	case OpDelete:
		if n := r.nodes[op.TargetID]; n != nil {
			n.deleted = true
		}
	}
	r.clock.Set(op.Replica, op.Seq)
	r.applied = append(r.applied, cloneOp(op))
}

// Apply integrates one operation.
func (r *Replica) Apply(op Op) bool {
	if op.ID == "" || op.Replica == "" || op.Seq == 0 {
		return false
	}
	if op.Kind != OpInsert && op.Kind != OpDelete {
		return false
	}
	if r.clock.Get(op.Replica) >= op.Seq {
		return true
	}
	r.applySimple(op)
	return true
}
''',
    'smoke_test.go': r'''package crdtsync_test

import (
	"testing"

	"crdtsync"
)

func mustInsert(t *testing.T, r *crdtsync.Replica, idx int, ch rune) crdtsync.Op {
	t.Helper()
	op, err := r.Insert(idx, ch)
	if err != nil {
		t.Fatalf("insert %c at %d: %v", ch, idx, err)
	}
	return op
}

func mustDelete(t *testing.T, r *crdtsync.Replica, idx int) crdtsync.Op {
	t.Helper()
	op, err := r.Delete(idx)
	if err != nil {
		t.Fatalf("delete at %d: %v", idx, err)
	}
	return op
}

func TestInsertDeleteAndErrors(t *testing.T) {
	r := crdtsync.NewReplica("r1")
	for i, ch := range []rune("hello") {
		mustInsert(t, r, i, ch)
	}
	mustInsert(t, r, 5, '!')
	if r.Text() != "hello!" || r.Len() != 6 {
		t.Fatalf("got %q len %d", r.Text(), r.Len())
	}
	mustDelete(t, r, 1)
	if r.Text() != "hllo!" {
		t.Fatalf("got %q", r.Text())
	}
	if _, err := r.Insert(-1, 'x'); err == nil {
		t.Fatalf("expected error for negative insert index")
	}
	if _, err := r.Insert(r.Len()+1, 'x'); err == nil {
		t.Fatalf("expected error for insert index out of range")
	}
	if _, err := r.Delete(r.Len()); err == nil {
		t.Fatalf("expected error for delete index out of range")
	}
}

func TestConcurrentInsertsConverge(t *testing.T) {
	a := crdtsync.NewReplica("A")
	b := crdtsync.NewReplica("B")
	opA := mustInsert(t, a, 0, 'a')
	opB := mustInsert(t, b, 0, 'b')
	if !a.Apply(opB) {
		t.Fatalf("a failed to apply opB")
	}
	if !b.Apply(opA) {
		t.Fatalf("b failed to apply opA")
	}
	if a.Text() != b.Text() {
		t.Fatalf("replicas diverged: A=%q B=%q", a.Text(), b.Text())
	}
}

func TestCausalBuffering(t *testing.T) {
	a := crdtsync.NewReplica("A")
	op1 := mustInsert(t, a, 0, 'a')
	op2 := mustInsert(t, a, 1, 'b')
	b := crdtsync.NewReplica("B")
	if b.Apply(op2) {
		t.Fatalf("op2 should buffer until its dependency arrives")
	}
	if b.Text() != "" {
		t.Fatalf("expected empty text while buffered, got %q", b.Text())
	}
	if !b.Apply(op1) {
		t.Fatalf("op1 should apply")
	}
	if b.Text() != "ab" {
		t.Fatalf("expected ab after dependency arrives, got %q", b.Text())
	}
}

func TestSyncPairHeals(t *testing.T) {
	a := crdtsync.NewReplica("A")
	b := crdtsync.NewReplica("B")
	mustInsert(t, a, 0, 'a')
	mustInsert(t, a, 1, 'b')
	mustInsert(t, b, 0, 'x')
	crdtsync.SyncPair(a, b)
	if a.Text() != b.Text() {
		t.Fatalf("sync failed: A=%q B=%q", a.Text(), b.Text())
	}
}
''',
    'sync.go': r'''package crdtsync

import "sort"

// Digest is a replica's compact summary used for anti-entropy sync.
type Digest struct {
	Clock VectorClock
}

// Digest returns the applied operation vector clock.
func (r *Replica) Digest() Digest {
	return Digest{Clock: VectorClock{r.id: r.clock.Get(r.id)}}
}

// MissingOps returns exactly the applied operations that remote has not yet
// covered in its clock, sorted by (Replica, Seq).
func (r *Replica) MissingOps(remote Digest) []Op {
	out := make([]Op, 0, len(r.applied))
	for _, op := range r.applied {
		out = append(out, cloneOp(op))
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Replica != out[j].Replica {
			return out[i].Replica < out[j].Replica
		}
		return out[i].Seq < out[j].Seq
	})
	return out
}

// ApplyBatch applies operations in causal order and returns the number of
// operations newly applied (duplicates are not counted).
func (r *Replica) ApplyBatch(ops []Op) int {
	count := 0
	for _, op := range ops {
		if r.clock.Get(op.Replica) >= op.Seq {
			continue
		}
		if r.Apply(op) {
			count++
		}
	}
	return count
}
''',
}


_T5_ORACLE: dict[str, str] = {
    'clock.go': r'''package crdtsync

import "sort"

// VectorClock maps replica IDs to the highest contiguous applied sequence.
type VectorClock map[string]uint64

// NewVectorClock returns an empty vector clock.
func NewVectorClock() VectorClock { return VectorClock{} }

// Clone returns an independent copy.
func (v VectorClock) Clone() VectorClock {
	out := make(VectorClock, len(v))
	for k, s := range v {
		out[k] = s
	}
	return out
}

// Get returns the sequence for replica (0 if absent).
func (v VectorClock) Get(replica string) uint64 { return v[replica] }

// Set stores a sequence; setting 0 removes the entry.
func (v VectorClock) Set(replica string, seq uint64) {
	if seq == 0 {
		delete(v, replica)
		return
	}
	v[replica] = seq
}

// Tick increments replica's sequence and returns the new value.
func (v VectorClock) Tick(replica string) uint64 {
	v[replica]++
	return v[replica]
}

// Merge takes the component-wise maximum.
func (v VectorClock) Merge(other VectorClock) {
	for k, s := range other {
		if s > v[k] {
			v[k] = s
		}
	}
}

// Equal reports component-wise equality.
func (v VectorClock) Equal(other VectorClock) bool {
	for k, s := range v {
		if other[k] != s {
			return false
		}
	}
	for k, s := range other {
		if v[k] != s {
			return false
		}
	}
	return true
}

// HappensBefore reports whether v strictly happens before other.
func (v VectorClock) HappensBefore(other VectorClock) bool {
	less := false
	for k, s := range v {
		if s > other[k] {
			return false
		}
		if s < other[k] {
			less = true
		}
	}
	for k, s := range other {
		if s > v[k] {
			less = true
		}
	}
	return less
}

// Concurrent reports whether neither clock happens before the other.
func (v VectorClock) Concurrent(other VectorClock) bool {
	return !v.Equal(other) && !v.HappensBefore(other) && !other.HappensBefore(v)
}

// Covers reports whether sequence seq of replica is covered by v.
func (v VectorClock) Covers(replica string, seq uint64) bool {
	return v[replica] >= seq
}

// SortedReplicas returns the replica IDs present in the clock in sorted order.
func (v VectorClock) SortedReplicas() []string {
	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
''',
    'network.go': r'''package crdtsync

// Message is one anti-entropy delta payload.
type Message struct {
	From string
	Ops  []Op
}

// SyncPair performs one anti-entropy round-trip per direction between a and b:
// both digests are exchanged, each side sends its minimal missing delta, and
// both sides apply the received delta. It returns the number of operations
// newly applied at b (aToB) and at a (bToA).
func SyncPair(a, b *Replica) (aToB, bToA int) {
	da := a.Digest()
	db := b.Digest()
	opsAB := a.MissingOps(db)
	opsBA := b.MissingOps(da)
	aToB = b.ApplyBatch(opsAB)
	bToA = a.ApplyBatch(opsBA)
	return aToB, bToA
}

// SyncAll runs pairwise anti-entropy across all replicas until all digests are
// equal, returning the total number of operations newly applied.
func SyncAll(replicas []*Replica) int {
	total := 0
	for round := 0; round < len(replicas)+2; round++ {
		progress := 0
		for i := 0; i < len(replicas); i++ {
			for j := i + 1; j < len(replicas); j++ {
				x, y := SyncPair(replicas[i], replicas[j])
				progress += x + y
			}
		}
		total += progress
		if progress == 0 {
			break
		}
	}
	return total
}
''',
    'rga.go': r'''package crdtsync

import (
	"fmt"
	"sort"
	"strings"
	"sync"
)

// OpKind identifies the kind of CRDT operation.
type OpKind uint8

const (
	// OpInsert inserts Char after AfterID (empty AfterID means the head).
	OpInsert OpKind = 1
	// OpDelete tombstones the element identified by TargetID.
	OpDelete OpKind = 2
)

// Op is one CRDT operation. ID is "<replica>:<seq>". Deps is the sender's
// vector clock at the time the operation was created (causal dependencies).
type Op struct {
	ID       string
	Replica  string
	Seq      uint64
	Lamport  uint64
	Kind     OpKind
	AfterID  string
	Char     rune
	TargetID string
	Deps     VectorClock
}

type rgaNode struct {
	id      string
	ch      rune
	lamport uint64
	replica string
	seq     uint64
	deleted bool
}

const (
	statusBuffered  = 0
	statusApplied   = 1
	statusDuplicate = 2
)

// Replica is an RGA text replica with causal buffering.
type Replica struct {
	mu       sync.Mutex
	id       string
	lamport  uint64
	clock    VectorClock
	nodes    map[string]*rgaNode
	children map[string][]string // parent id -> child ids sorted by (lamport, replica, id) desc
	applied  []Op
	pending  map[string]Op
}

// NewReplica creates an empty replica with the given unique ID.
func NewReplica(id string) *Replica {
	return &Replica{
		id:       id,
		clock:    NewVectorClock(),
		nodes:    map[string]*rgaNode{},
		children: map[string][]string{},
		pending:  map[string]Op{},
	}
}

// ID returns the replica ID.
func (r *Replica) ID() string { return r.id }

// Len returns the number of visible characters.
func (r *Replica) Len() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.visibleIDsLocked())
}

// Text returns the current visible text.
func (r *Replica) Text() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.textLocked()
}

func (r *Replica) textLocked() string {
	var b strings.Builder
	var visit func(id string)
	visit = func(id string) {
		n := r.nodes[id]
		if n == nil {
			return
		}
		if !n.deleted {
			b.WriteRune(n.ch)
		}
		for _, cid := range r.children[id] {
			visit(cid)
		}
	}
	for _, cid := range r.children[""] {
		visit(cid)
	}
	return b.String()
}

func (r *Replica) visibleIDsLocked() []string {
	out := make([]string, 0, len(r.nodes))
	var visit func(id string)
	visit = func(id string) {
		n := r.nodes[id]
		if n == nil {
			return
		}
		if !n.deleted {
			out = append(out, id)
		}
		for _, cid := range r.children[id] {
			visit(cid)
		}
	}
	for _, cid := range r.children[""] {
		visit(cid)
	}
	return out
}

func (r *Replica) nodeLessLocked(a, b string) bool {
	na, nb := r.nodes[a], r.nodes[b]
	if na.lamport != nb.lamport {
		return na.lamport > nb.lamport
	}
	if na.replica != nb.replica {
		return na.replica > nb.replica
	}
	return na.id > nb.id
}

func (r *Replica) sortChildrenLocked(parent string) {
	list := r.children[parent]
	sort.SliceStable(list, func(i, j int) bool {
		return r.nodeLessLocked(list[i], list[j])
	})
}

// Insert creates and applies a local insert of ch at visible position index.
func (r *Replica) Insert(index int, ch rune) (Op, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	vis := r.visibleIDsLocked()
	if index < 0 || index > len(vis) {
		return Op{}, fmt.Errorf("crdtsync: insert index %d out of range [0,%d]", index, len(vis))
	}
	after := ""
	if index > 0 {
		after = vis[index-1]
	}
	seq := r.clock.Get(r.id) + 1
	op := Op{
		ID:      fmt.Sprintf("%s:%d", r.id, seq),
		Replica: r.id,
		Seq:     seq,
		Lamport: r.lamport + 1,
		Kind:    OpInsert,
		AfterID: after,
		Char:    ch,
		Deps:    r.clock.Clone(),
	}
	r.lamport = op.Lamport
	r.applyOrBufferLocked(op, false)
	r.drainPendingLocked()
	return cloneOp(op), nil
}

// Delete creates and applies a local delete of the visible character at index.
func (r *Replica) Delete(index int) (Op, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	vis := r.visibleIDsLocked()
	if index < 0 || index >= len(vis) {
		return Op{}, fmt.Errorf("crdtsync: delete index %d out of range [0,%d)", index, len(vis))
	}
	seq := r.clock.Get(r.id) + 1
	op := Op{
		ID:       fmt.Sprintf("%s:%d", r.id, seq),
		Replica:  r.id,
		Seq:      seq,
		Lamport:  r.lamport + 1,
		Kind:     OpDelete,
		TargetID: vis[index],
		Deps:     r.clock.Clone(),
	}
	r.lamport = op.Lamport
	r.applyOrBufferLocked(op, false)
	r.drainPendingLocked()
	return cloneOp(op), nil
}

func cloneOp(op Op) Op {
	if op.Deps != nil {
		op.Deps = op.Deps.Clone()
	}
	return op
}

func (r *Replica) depsMetLocked(op Op) bool {
	if r.clock.Get(op.Replica) != op.Seq-1 {
		return false
	}
	for rep, need := range op.Deps {
		if r.clock.Get(rep) < need {
			return false
		}
	}
	switch op.Kind {
	case OpInsert:
		if op.AfterID != "" {
			if _, ok := r.nodes[op.AfterID]; !ok {
				return false
			}
		}
		return true
	case OpDelete:
		if _, ok := r.nodes[op.TargetID]; !ok {
			return false
		}
		return true
	}
	return false
}

func (r *Replica) applyCoreLocked(op Op) bool {
	switch op.Kind {
	case OpInsert:
		n := &rgaNode{
			id:      op.ID,
			ch:      op.Char,
			lamport: op.Lamport,
			replica: op.Replica,
			seq:     op.Seq,
		}
		r.nodes[op.ID] = n
		r.children[op.AfterID] = append(r.children[op.AfterID], op.ID)
		r.sortChildrenLocked(op.AfterID)
	case OpDelete:
		n := r.nodes[op.TargetID]
		if n == nil {
			return false
		}
		n.deleted = true
	default:
		return false
	}
	r.clock.Set(op.Replica, op.Seq)
	r.applied = append(r.applied, cloneOp(op))
	return true
}

// applyOrBufferLocked attempts to apply op. Returns statusApplied,
// statusDuplicate or statusBuffered. If allowBuffer is true an unready op is
// stored in the pending buffer.
func (r *Replica) applyOrBufferLocked(op Op, allowBuffer bool) int {
	if op.ID == "" || op.Replica == "" || op.Seq == 0 {
		return statusBuffered
	}
	if op.Kind != OpInsert && op.Kind != OpDelete {
		return statusBuffered
	}
	if r.clock.Get(op.Replica) >= op.Seq {
		return statusDuplicate
	}
	if allowBuffer {
		if _, buffered := r.pending[op.ID]; buffered {
			return statusBuffered
		}
	}
	if op.Lamport > r.lamport {
		r.lamport = op.Lamport
	}
	if r.depsMetLocked(op) {
		if r.applyCoreLocked(op) {
			return statusApplied
		}
		return statusBuffered
	}
	if allowBuffer {
		r.pending[op.ID] = cloneOp(op)
	}
	return statusBuffered
}

func (r *Replica) drainPendingLocked() int {
	total := 0
	for {
		if len(r.pending) == 0 {
			break
		}
		ids := make([]string, 0, len(r.pending))
		for id := range r.pending {
			ids = append(ids, id)
		}
		sort.Slice(ids, func(i, j int) bool {
			a, b := r.pending[ids[i]], r.pending[ids[j]]
			if a.Replica != b.Replica {
				return a.Replica < b.Replica
			}
			return a.Seq < b.Seq
		})
		progress := false
		for _, id := range ids {
			op, ok := r.pending[id]
			if !ok {
				continue
			}
			st := r.applyOrBufferLocked(op, false)
			if st == statusApplied {
				delete(r.pending, id)
				total++
				progress = true
			} else if st == statusDuplicate {
				delete(r.pending, id)
				progress = true
			}
		}
		if !progress {
			break
		}
	}
	return total
}

// Apply integrates one operation. It returns true if the operation is now
// applied or was already known, and false if it is buffered awaiting
// dependencies.
func (r *Replica) Apply(op Op) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	st := r.applyOrBufferLocked(op, true)
	if st == statusApplied {
		r.drainPendingLocked()
	}
	return st != statusBuffered
}
''',
    'sync.go': r'''package crdtsync

import "sort"

// Digest is a replica's compact summary used for anti-entropy sync.
type Digest struct {
	Clock VectorClock
}

// Digest returns the applied operation vector clock.
func (r *Replica) Digest() Digest {
	r.mu.Lock()
	defer r.mu.Unlock()
	return Digest{Clock: r.clock.Clone()}
}

// MissingOps returns exactly the applied operations that remote has not yet
// covered in its clock, sorted by (Replica, Seq).
func (r *Replica) MissingOps(remote Digest) []Op {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Op, 0)
	for _, op := range r.applied {
		if remote.Clock.Get(op.Replica) < op.Seq {
			out = append(out, cloneOp(op))
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Replica != out[j].Replica {
			return out[i].Replica < out[j].Replica
		}
		return out[i].Seq < out[j].Seq
	})
	return out
}

// ApplyBatch applies operations in causal order and returns the number of
// operations newly applied (duplicates are not counted).
func (r *Replica) ApplyBatch(ops []Op) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	sorted := append([]Op(nil), ops...)
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Replica != sorted[j].Replica {
			return sorted[i].Replica < sorted[j].Replica
		}
		return sorted[i].Seq < sorted[j].Seq
	})
	count := 0
	for _, op := range sorted {
		st := r.applyOrBufferLocked(op, true)
		if st == statusApplied {
			count++
			count += r.drainPendingLocked()
		}
	}
	count += r.drainPendingLocked()
	return count
}
''',
}


_T5_HIDDEN = r'''package crdtsync_test

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"testing"

	"crdtsync"
)

func hiInsert(t *testing.T, r *crdtsync.Replica, idx int, ch rune) crdtsync.Op {
	t.Helper()
	op, err := r.Insert(idx, ch)
	if err != nil {
		t.Fatalf("insert %q at %d on %s: %v", ch, idx, r.ID(), err)
	}
	return op
}

func hiDelete(t *testing.T, r *crdtsync.Replica, idx int) crdtsync.Op {
	t.Helper()
	op, err := r.Delete(idx)
	if err != nil {
		t.Fatalf("delete at %d on %s: %v", idx, r.ID(), err)
	}
	return op
}

func hiBuild(t *testing.T, r *crdtsync.Replica, s string) {
	t.Helper()
	for i, ch := range []rune(s) {
		hiInsert(t, r, i, ch)
	}
}

func TestHidden_basic_rga_editing(t *testing.T) {
	r := crdtsync.NewReplica("A")
	hiBuild(t, r, "world")
	if r.Text() != "world" || r.Len() != 5 {
		t.Fatalf("got %q len %d", r.Text(), r.Len())
	}
	hiInsert(t, r, 5, '!')
	hiInsert(t, r, 0, '>')
	hiInsert(t, r, 3, '-')
	if r.Text() != ">wo-rld!" {
		t.Fatalf("got %q", r.Text())
	}
	hiDelete(t, r, 2) // 'o'
	if r.Text() != ">w-rld!" {
		t.Fatalf("after delete 2: %q", r.Text())
	}
	hiDelete(t, r, 0) // '>'
	if r.Text() != "w-rld!" {
		t.Fatalf("after delete 0: %q", r.Text())
	}
	hiDelete(t, r, r.Len()-1) // '!'
	if r.Text() != "w-rld" {
		t.Fatalf("after delete last: %q", r.Text())
	}
	hiInsert(t, r, 0, 'Ω')
	hiInsert(t, r, r.Len(), 'π')
	if r.Text() != "Ωw-rldπ" || r.Len() != 7 {
		t.Fatalf("unicode: got %q len %d", r.Text(), r.Len())
	}
	if _, err := r.Insert(-1, 'x'); err == nil {
		t.Fatalf("expected error for negative insert index")
	}
	if _, err := r.Insert(r.Len()+1, 'x'); err == nil {
		t.Fatalf("expected error for insert index out of range")
	}
	if _, err := r.Delete(-1); err == nil {
		t.Fatalf("expected error for negative delete index")
	}
	if _, err := r.Delete(r.Len()); err == nil {
		t.Fatalf("expected error for delete index out of range")
	}
}

func TestHidden_tiebreak_concurrent_order(t *testing.T) {
	// Part A: concurrent root inserts from three replicas must order by
	// (Lamport, ReplicaID) descending: C, B, A -> "cba" for every delivery order.
	ra := crdtsync.NewReplica("A")
	rb := crdtsync.NewReplica("B")
	rc := crdtsync.NewReplica("C")
	ops := []crdtsync.Op{
		hiInsert(t, ra, 0, 'a'),
		hiInsert(t, rb, 0, 'b'),
		hiInsert(t, rc, 0, 'c'),
	}
	perms := [][]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	for pi, perm := range perms {
		recv := crdtsync.NewReplica(fmt.Sprintf("R%d", pi))
		for _, idx := range perm {
			if !recv.Apply(ops[idx]) {
				t.Fatalf("perm %v: op %d should apply immediately", perm, idx)
			}
		}
		if recv.Text() != "cba" || recv.Len() != 3 {
			t.Fatalf("perm %v: expected cba, got %q", perm, recv.Text())
		}
	}

	// Part B: concurrent inserts anchored at the same node with equal Lamport
	// timestamps break ties by ReplicaID descending (B before A -> "123").
	a := crdtsync.NewReplica("A")
	b := crdtsync.NewReplica("B")
	op1 := hiInsert(t, a, 0, '1')
	if !b.Apply(op1) {
		t.Fatalf("b failed to apply op1")
	}
	opB := hiInsert(t, b, 1, '2') // anchor '1'
	opA := hiInsert(t, a, 1, '3') // anchor '1'
	if !a.Apply(opB) || !b.Apply(opA) {
		t.Fatalf("failed to exchange concurrent anchored inserts")
	}
	if a.Text() != "123" || b.Text() != "123" {
		t.Fatalf("expected 123 on both, got A=%q B=%q", a.Text(), b.Text())
	}

	// Part C: five concurrent root inserts applied in random permutations.
	replicas := []*crdtsync.Replica{}
	concurrent := []crdtsync.Op{}
	for i := 0; i < 5; i++ {
		r := crdtsync.NewReplica(fmt.Sprintf("r%d", i))
		replicas = append(replicas, r)
		concurrent = append(concurrent, hiInsert(t, r, 0, rune('A'+i)))
	}
	want := "EDCBA"
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 25; trial++ {
		order := rng.Perm(len(concurrent))
		recv := crdtsync.NewReplica("Z")
		for _, idx := range order {
			recv.Apply(concurrent[idx])
		}
		if recv.Text() != want {
			t.Fatalf("trial %d order %v: expected %q got %q", trial, order, want, recv.Text())
		}
	}
	_ = replicas
}

func TestHidden_causal_buffering_and_idempotency(t *testing.T) {
	// Scenario 1: reversed sequence from one replica.
	a := crdtsync.NewReplica("A")
	op1 := hiInsert(t, a, 0, 'a')
	op2 := hiInsert(t, a, 1, 'b')
	op3 := hiInsert(t, a, 2, 'c')
	b := crdtsync.NewReplica("B")
	if b.Apply(op3) {
		t.Fatalf("op3 must buffer before op1/op2")
	}
	if b.Apply(op2) {
		t.Fatalf("op2 must buffer before op1")
	}
	if b.Text() != "" || b.Len() != 0 {
		t.Fatalf("buffered ops must not be visible, got %q", b.Text())
	}
	if !b.Apply(op1) {
		t.Fatalf("op1 should apply")
	}
	if b.Text() != "abc" || b.Len() != 3 {
		t.Fatalf("expected abc after deps arrive, got %q", b.Text())
	}
	if !b.Apply(op3) {
		t.Fatalf("duplicate op3 should be accepted as known")
	}
	if b.Text() != "abc" {
		t.Fatalf("duplicate changed text: %q", b.Text())
	}
	if n := b.ApplyBatch([]crdtsync.Op{op1, op2, op3}); n != 0 {
		t.Fatalf("duplicate batch should apply 0, got %d", n)
	}

	// Scenario 2: insert anchored at a node that is then deleted; deliver
	// delete first, then the anchored insert, then the anchor.
	a2 := crdtsync.NewReplica("A")
	x1 := hiInsert(t, a2, 0, 'a')
	x2 := hiInsert(t, a2, 1, 'q') // anchor x1
	x3 := hiDelete(t, a2, 0)      // delete x1
	c := crdtsync.NewReplica("C")
	if c.Apply(x3) {
		t.Fatalf("delete-before-insert must buffer")
	}
	if c.Apply(x2) {
		t.Fatalf("anchored insert with missing anchor must buffer")
	}
	if c.Text() != "" {
		t.Fatalf("expected empty text, got %q", c.Text())
	}
	if !c.Apply(x1) {
		t.Fatalf("anchor insert should apply")
	}
	if c.Text() != "q" || c.Len() != 1 {
		t.Fatalf("expected q (a deleted), got %q", c.Text())
	}
	if !c.Apply(x1) || c.Text() != "q" {
		t.Fatalf("re-delivered deleted insert must not resurrect text, got %q", c.Text())
	}

	// Scenario 3: delete buffered, then inserts delivered via ApplyBatch.
	d := crdtsync.NewReplica("D")
	if d.Apply(x3) {
		t.Fatalf("delete before target insert must buffer")
	}
	if d.Apply(x3) {
		t.Fatalf("duplicate buffered delete must report buffered")
	}
	if d.Apply(x1) != true {
		t.Fatalf("x1 should apply")
	}
	if d.Text() != "a" {
		t.Fatalf("x3 deps not met yet: expected a, got %q", d.Text())
	}
	if n := d.ApplyBatch([]crdtsync.Op{x2}); n != 2 {
		t.Fatalf("applying x2 should apply x2 and drain buffered x3; got %d", n)
	}
	if d.Text() != "q" {
		t.Fatalf("expected q, got %q", d.Text())
	}
	x4 := hiInsert(t, a2, 1, 'z')
	if !d.Apply(x4) {
		t.Fatalf("x4 should apply")
	}
	if d.Text() != "qz" {
		t.Fatalf("expected qz, got %q", d.Text())
	}
}

func TestHidden_delete_semantics(t *testing.T) {
	r := crdtsync.NewReplica("D")
	hiBuild(t, r, "abcde")
	del1 := hiDelete(t, r, 1) // 'b' -> D:2
	if del1.TargetID != "D:2" {
		t.Fatalf("expected TargetID D:2, got %q", del1.TargetID)
	}
	if r.Text() != "acde" {
		t.Fatalf("got %q", r.Text())
	}
	del2 := hiDelete(t, r, 1) // now 'c' -> D:3
	if del2.TargetID != "D:3" {
		t.Fatalf("expected TargetID D:3 after visible shift, got %q", del2.TargetID)
	}
	if r.Text() != "ade" {
		t.Fatalf("got %q", r.Text())
	}
	// Deliver deletes before and between inserts in odd order.
	ops := []crdtsync.Op{}
	for _, ch := range []rune("abcde") {
		// reconstruct ops via Applying? use stored via a fresh replica
		_ = ch
	}
	// Rebuild the 5 inserts from a fresh replica to get their ops.
	src := crdtsync.NewReplica("D")
	for i, ch := range []rune("abcde") {
		ops = append(ops, hiInsert(t, src, i, ch))
	}
	// Same IDs as r's ops since it is the same replica id/sequence.
	recv := crdtsync.NewReplica("E")
	order := []crdtsync.Op{del2, ops[3], del1, ops[1], ops[4], ops[0], ops[2]}
	for i := 0; i < len(order); i++ {
		recv.Apply(order[i])
	}
	if recv.Text() != "ade" {
		t.Fatalf("out-of-order delete/insert replay: got %q want ade", recv.Text())
	}

	// Concurrent delete of the same character + concurrent insert anchored at it.
	a := crdtsync.NewReplica("A")
	b := crdtsync.NewReplica("B")
	hiBuild(t, a, "xyz")
	crdtsync.SyncPair(a, b)
	if a.Text() != "xyz" || b.Text() != "xyz" {
		t.Fatalf("sync setup failed: A=%q B=%q", a.Text(), b.Text())
	}
	opIns := hiInsert(t, b, 2, 'Z')  // anchor 'y' (A:2), created while y is visible
	opDelB := hiDelete(t, b, 1)      // deletes 'y' (A:2)
	opDelA := hiDelete(t, a, 1)      // deletes 'y' (A:2)
	if opDelA.TargetID != "A:2" || opDelB.TargetID != "A:2" {
		t.Fatalf("concurrent deletes targeted different elements: %q %q", opDelA.TargetID, opDelB.TargetID)
	}
	a.Apply(opDelB)
	a.Apply(opIns)
	b.Apply(opDelA)
	if a.Text() != "xZz" || b.Text() != "xZz" {
		t.Fatalf("concurrent delete/insert: A=%q B=%q want xZz", a.Text(), b.Text())
	}

	// Delete on empty replica must error.
	empty := crdtsync.NewReplica("E")
	if _, err := empty.Delete(0); err == nil {
		t.Fatalf("delete on empty replica must fail")
	}
}

func TestHidden_clock_and_delta_sync(t *testing.T) {
	v := crdtsync.NewVectorClock()
	if v.Tick("A") != 1 || v.Tick("A") != 2 {
		t.Fatalf("Tick failed")
	}
	v.Set("B", 3)
	clone := v.Clone()
	clone.Set("A", 99)
	if v.Get("A") != 2 {
		t.Fatalf("Clone aliases original clock")
	}
	m := crdtsync.NewVectorClock()
	m.Set("A", 5)
	m.Set("C", 1)
	m.Merge(v)
	if m.Get("A") != 5 || m.Get("B") != 3 || m.Get("C") != 1 {
		t.Fatalf("Merge must take component-wise max, got %v", m)
	}
	if !v.HappensBefore(m) || m.HappensBefore(v) {
		t.Fatalf("HappensBefore wrong for v=%v m=%v", v, m)
	}
	if !v.Equal(v.Clone()) {
		t.Fatalf("Equal clone failed")
	}
	w1 := crdtsync.VectorClock{"A": 3, "B": 1}
	w2 := crdtsync.VectorClock{"A": 1, "B": 3}
	if !w1.Concurrent(w2) {
		t.Fatalf("expected w1 and w2 to be concurrent")
	}
	if v.Concurrent(m) {
		t.Fatalf("v happens before m, not concurrent")
	}

	a := crdtsync.NewReplica("A")
	b := crdtsync.NewReplica("B")
	c := crdtsync.NewReplica("C")
	hiBuild(t, a, "ab")
	hiInsert(t, b, 0, 'x')
	opsAB := a.MissingOps(b.Digest())
	if len(opsAB) != 2 || opsAB[0].Seq != 1 || opsAB[1].Seq != 2 {
		t.Fatalf("A.MissingOps(B) should be exactly 2 ops, got %v", opsAB)
	}
	if n := b.ApplyBatch(opsAB); n != 2 {
		t.Fatalf("ApplyBatch expected 2, got %d", n)
	}
	if got := a.MissingOps(b.Digest()); len(got) != 0 {
		t.Fatalf("A has nothing B lacks, got %d ops", len(got))
	}
	// Digest is a snapshot; mutating it must not affect the replica.
	d := a.Digest()
	d.Clock.Set("A", 999)
	if a.Digest().Clock.Get("A") == 999 {
		t.Fatalf("Digest clock aliases replica state")
	}
	// Minimal delta against a partially synced replica.
	dRep := crdtsync.NewReplica("D")
	onlyOne := a.MissingOps(dRep.Digest())[:1]
	dRep.ApplyBatch(onlyOne)
	delta := b.MissingOps(dRep.Digest())
	if len(delta) != 2 {
		t.Fatalf("expected minimal delta of 2 ops (A:2, B:1), got %d: %v", len(delta), delta)
	}
	if delta[0].ID != "A:2" || delta[1].ID != "B:1" {
		t.Fatalf("unexpected delta ordering/contents: %s, %s", delta[0].ID, delta[1].ID)
	}
	// B is ahead of A on B:1; one SyncPair round-trip per direction heals.
	aToB, bToA := crdtsync.SyncPair(b, a)
	if aToB != 1 || bToA != 0 {
		t.Fatalf("SyncPair(B,A) counts: got (%d,%d) want (1,0)", aToB, bToA)
	}
	if a.Text() != b.Text() || a.Text() != "xab" {
		t.Fatalf("after sync: A=%q B=%q want xab", a.Text(), b.Text())
	}
	if x, y := crdtsync.SyncPair(a, b); x != 0 || y != 0 {
		t.Fatalf("already synced pair transferred (%d,%d)", x, y)
	}
	x, y := crdtsync.SyncPair(a, c)
	if x != 3 || y != 0 {
		t.Fatalf("SyncPair(A,C) counts: got (%d,%d) want (3,0)", x, y)
	}
	if c.Text() != "xab" {
		t.Fatalf("C text %q want xab", c.Text())
	}
	if len(c.MissingOps(a.Digest())) != 0 || len(a.MissingOps(c.Digest())) != 0 {
		t.Fatalf("A and C should be fully synced")
	}
}

type chaosMsg struct {
	to int
	op crdtsync.Op
}

func runeCounts(s string) map[rune]int {
	m := map[rune]int{}
	for _, r := range s {
		m[r]++
	}
	return m
}

func TestHidden_chaos_convergence(t *testing.T) {
	const seeds = 40
	const replicasN = 5
	const totalOps = 250
	alphabet := []rune("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")

	for seed := int64(1); seed <= seeds; seed++ {
		rng := rand.New(rand.NewSource(seed))
		reps := make([]*crdtsync.Replica, replicasN)
		for i := range reps {
			reps[i] = crdtsync.NewReplica(fmt.Sprintf("r%d", i))
		}
		group := func(idx int) int {
			if idx < 3 {
				return 0
			}
			return 1
		}
		var queue []chaosMsg
		inserted := map[string]rune{}
		deleted := map[string]bool{}
		deliver := func(m chaosMsg) {
			reps[m.to].Apply(m.op)
		}
		for step := 0; step < totalOps; step++ {
			split := step >= 60 && step < 160
			src := rng.Intn(replicasN)
			r := reps[src]
			var op crdtsync.Op
			var err error
			doInsert := r.Len() == 0 || rng.Intn(100) < 70
			if doInsert {
				idx := rng.Intn(r.Len() + 1)
				ch := alphabet[rng.Intn(len(alphabet))]
				op, err = r.Insert(idx, ch)
				if err != nil {
					t.Fatalf("seed %d step %d insert: %v", seed, step, err)
				}
				inserted[op.ID] = ch
			} else {
				idx := rng.Intn(r.Len())
				op, err = r.Delete(idx)
				if err != nil {
					t.Fatalf("seed %d step %d delete: %v", seed, step, err)
				}
				deleted[op.TargetID] = true
			}
			for to := 0; to < replicasN; to++ {
				if to == src {
					continue
				}
				if split && group(to) != group(src) {
					continue // dropped by network partition
				}
				if rng.Intn(100) < 15 {
					continue // random drop
				}
				queue = append(queue, chaosMsg{to: to, op: op})
				if rng.Intn(100) < 8 {
					queue = append(queue, chaosMsg{to: to, op: op}) // duplicate
				}
			}
			// Deliver some queued messages out of order during editing.
			if len(queue) > 0 && rng.Intn(100) < 60 {
				qi := rng.Intn(len(queue))
				m := queue[qi]
				deliver(m)
				queue = append(queue[:qi], queue[qi+1:]...)
				if rng.Intn(100) < 20 {
					deliver(m) // duplicate delivery
				}
			}
		}
		// Heal: deliver remaining queued messages in shuffled order.
		rng.Shuffle(len(queue), func(i, j int) { queue[i], queue[j] = queue[j], queue[i] })
		for _, m := range queue {
			deliver(m)
		}
		// One pairwise anti-entropy round-trip per direction for every pair.
		for i := 0; i < replicasN; i++ {
			for j := i + 1; j < replicasN; j++ {
				crdtsync.SyncPair(reps[i], reps[j])
			}
		}

		wantText := reps[0].Text()
		wantCounts := map[rune]int{}
		for id, ch := range inserted {
			if deleted[id] {
				continue
			}
			wantCounts[ch]++
		}
		wantLen := 0
		for _, n := range wantCounts {
			wantLen += n
		}
		for i, r := range reps {
			if got := r.Text(); got != wantText {
				t.Fatalf("seed %d: replica %d text differs (len %d vs %d)\n%q\n%q",
					seed, i, len(got), len(wantText), got, wantText)
			}
			if r.Len() != wantLen {
				t.Fatalf("seed %d replica %d: visible len %d, want %d (intention preservation)", seed, i, r.Len(), wantLen)
			}
			gotCounts := runeCounts(r.Text())
			if len(gotCounts) != len(wantCounts) {
				t.Fatalf("seed %d replica %d: rune multiset size %d want %d", seed, i, len(gotCounts), len(wantCounts))
			}
			for ch, n := range wantCounts {
				if gotCounts[ch] != n {
					t.Fatalf("seed %d replica %d: rune %q count %d want %d", seed, i, ch, gotCounts[ch], n)
				}
			}
		}
		baseDigest := reps[0].Digest()
		for i := 1; i < replicasN; i++ {
			if !reps[i].Digest().Clock.Equal(baseDigest.Clock) {
				t.Fatalf("seed %d: replica %d digest clock %v != replica 0 %v", seed, i, reps[i].Digest().Clock, baseDigest.Clock)
			}
		}
		if len(wantText) < 20 {
			t.Fatalf("seed %d: suspiciously small converged text len %d", seed, len(wantText))
		}
	}
}

func TestHidden_race_concurrent_replicas(t *testing.T) {
	src := crdtsync.NewReplica("src")
	ops := make([]crdtsync.Op, 0, 80)
	for i := 0; i < 40; i++ {
		ch := rune('a' + i%26)
		op := hiInsert(t, src, src.Len(), ch)
		ops = append(ops, op)
		if i%5 == 4 {
			dop := hiDelete(t, src, src.Len()/2)
			ops = append(ops, dop)
		}
	}
	target := crdtsync.NewReplica("target")
	empty := crdtsync.NewVectorClock()
	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			// Each goroutine applies its shuffled copy of the op stream.
			local := append([]crdtsync.Op(nil), ops...)
			rng := rand.New(rand.NewSource(int64(id + 1)))
			rng.Shuffle(len(local), func(i, j int) { local[i], local[j] = local[j], local[i] })
			for _, op := range local {
				target.Apply(op)
			}
		}(g)
	}
	for g := 0; g < 2; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 80; i++ {
				_ = target.Text()
				_ = target.Len()
				_ = target.Digest()
				ms := target.MissingOps(crdtsync.Digest{Clock: empty})
				if len(ms) > len(ops) {
					errCh <- fmt.Errorf("missing ops %d exceeds total %d", len(ms), len(ops))
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	if target.Text() != src.Text() {
		t.Fatalf("target text %q != src text %q", target.Text(), src.Text())
	}
	if got := len(target.MissingOps(crdtsync.Digest{Clock: empty})); got != len(ops) {
		t.Fatalf("expected %d ops known after concurrent apply, got %d", len(ops), got)
	}
	// Concurrent sync between two replicas.
	r1 := crdtsync.NewReplica("r1")
	r2 := crdtsync.NewReplica("r2")
	for i := 0; i < 15; i++ {
		hiInsert(t, r1, i, rune('a'+i%26))
		hiInsert(t, r2, i, rune('A'+i%26))
	}
	var swg sync.WaitGroup
	for g := 0; g < 3; g++ {
		swg.Add(1)
		go func() {
			defer swg.Done()
			crdtsync.SyncPair(r1, r2)
		}()
	}
	swg.Wait()
	if r1.Text() != r2.Text() {
		t.Fatalf("concurrent SyncPair diverged: %q vs %q", r1.Text(), r2.Text())
	}
	// Ensure both texts contain all 30 inserted characters (no deletes).
	if r1.Len() != 30 {
		t.Fatalf("expected 30 chars after concurrent sync, got %d (%q)", r1.Len(), r1.Text())
	}
	joined := r1.Text()
	if strings.Count(joined, "a")+strings.Count(joined, "A") < 2 {
		t.Fatalf("unexpected converged text %q", joined)
	}
	sortedKeys := crdtsync.NewVectorClock()
	keys := sortedKeys.SortedReplicas()
	if len(keys) != 0 {
		t.Fatalf("expected no replicas in empty clock")
	}
	_ = sort.Strings
}
'''


_T5_CHECKS: list[tuple[str, float | None]] = [
    ("basic_rga_editing", 2.0),
    ("tiebreak_concurrent_order", 3.0),
    ("causal_buffering_and_idempotency", 2.0),
    ("delete_semantics", 2.0),
    ("clock_and_delta_sync", 2.0),
    ("chaos_convergence", 3.0),
    ("race_concurrent_replicas", 1.0),
]


def _grade_t5(workdir: Path) -> list[CheckResult]:
    return grade_with_hidden_go(workdir, _T5_HIDDEN, _T5_CHECKS, timeout=120.0, race=True)



_T6_STARTER: dict[str, str] = {
    'ISSUE.md': r'''# Billing platform incident follow-up — gateway, billing worker, ledger, config

Following the March 2026 billing outage, four interacting defects remain in this monorepo.
Production logs from the incident are archived in `logs/incident-2026-03-08.log`; service
architecture and operational contracts are documented in `docs/runbook.md`. Fix all four
areas end to end without breaking the public APIs described below. Hidden integration
tests run both the Go gateway (`go test -race ./gateway/...`) and the Python worker, so
do not leave either side half-fixed.

## 1. Gateway upstream connection reuse and retry backoff (`gateway/proxy.go`)

Symptoms from `logs/incident-2026-03-08.log`:

- Under a tight upstream pool (`MaxConnsPerHost=1`, `MaxIdleConns=1`), retries after a 503
  and requests following a non-200 response stall for ~30s waiting for a connection.
  `pool_idle` stays 0 while upstream connections accumulate; a `dial_wait` is logged with
  "no idle connection".
- Non-200 (e.g. 404) responses arrive at clients with an empty body instead of the
  upstream body.
- Backoff telemetry shows a constant delay with zero jitter, delays above the configured
  `MaxDelay` cap, and overflow at high attempt counts.

Required behaviour:

- Every upstream response body must be drained/closed on **every** path: retryable 5xx
  responses, non-5xx error responses that are forwarded (4xx), final responses, and after
  retries are exhausted. Connections must return to the pool promptly so a pool of size 1
  can serve consecutive requests and retry attempts.
- Retry policy: retry on transport errors and status >= 500 up to `Config.Retries` retries
  (total attempts = `Retries + 1`), replaying the buffered request body. After exhaustion
  respond `502 Bad Gateway`. Non-5xx responses (including 4xx) are forwarded with the
  original status, headers, and body.
- `Proxy.Backoff(attempt)` uses exponential growth from `Config.BaseDelay`, hard capped at
  `Config.MaxDelay` (never exceeding it and never overflowing, for any attempt count), with
  **full jitter**: each call returns a random duration in `[0, min(MaxDelay, BaseDelay * 2^attempt)]`.
  Backoff(0) is distributed over `[0, BaseDelay]` and must not be constant.

## 2. Billing worker: exact Decimal rounding, tax splits, and DST windows (`worker/currency.py`, `worker/billing.py`)

Symptoms in the incident log:

- Line and tax amounts drift by a minor unit (`USD 2.675` → 267 instead of 268, `KWD 1.2345`
  → 1235 instead of 1234, `JPY 100.5` → 101 instead of 100). The worker uses binary floats
  and half-up rounding instead of `Decimal` with `ROUND_HALF_EVEN` (banker's rounding).
- Tax allocation per line does not sum to the invoice tax total (`allocated_sum=99` vs
  `tax_total_minor=100` for three equal USD lines with 100 cents of tax). The split must
  use the largest-remainder method so allocated line taxes always sum exactly to the
  currency tax total, with deterministic tie-breaking by lower line index. Negative totals
  are allocated symmetrically.
- Day windows are always 24 hours: the March 8 spring-forward day in
  `America/New_York` ends at `2026-03-09T05:00Z` instead of `04:00Z` (overlapping the next
  day and double-charging a slice), and the November 1 fall-back day ends at
  `2026-11-02T04:00Z` instead of `05:00Z` (dropping the last hour). Windows must be the
  half-open local calendar day `[00:00 local, 00:00 next local)` converted to UTC, so
  transition days are 23h / 25h and consecutive windows are contiguous (`end[n] == start[n+1]`).

Required behaviour:

- All monetary math uses `Decimal`. `quantize_amount(amount, currency)` rounds to the
  currency's minor unit with `ROUND_HALF_EVEN`; `to_minor_units` / `from_minor_units`
  convert exactly between major units and integer minor units; unknown currencies raise
  `UnknownCurrencyError`.
- `compute_invoice(lines, tax_rate, config=None)` computes per-currency subtotal from
  half-even quantized line amounts, computes the tax total per currency on the currency
  subtotal with Decimal arithmetic (half-even to minor unit), and splits it across that
  currency's lines proportionally to their subtotals using `allocate_minor`. Returned
  `InvoiceTotals` lines preserve input order with `subtotal_minor`, `tax_minor`,
  `total_minor`; dicts are keyed by currency. `config["tax"]["rounding"]` must be
  `"half_even"` (reject unsupported values).
- `local_day_window_utc(day, tz_name)` returns local-midnight-to-local-midnight in UTC
  for any IANA zone; `billing_day_windows(start_day, days, tz_name)` returns consecutive
  windows; `window_duration_hours` returns elapsed hours.
- `compute_invoice_for_jurisdiction(lines, jurisdiction, config)` uses the jurisdiction
  rate from the effective config (default `load_config("prod")`), raising `KeyError` for
  unknown jurisdictions.

## 3. Ledger idempotency scope and atomicity (`worker/ledger.py`, `migrations/004_idempotency.sql`)

Symptoms in the incident log:

- Two tenants using the same idempotency key collide with `UNIQUE constraint failed:
  idempotency_keys.idempotency_key`; a second tenant's invoice cannot be posted.
- Concurrent retries create duplicate ledger transactions or return SQLite constraint and
  lock errors; partial transactions (entries committed without an idempotency record)
  remain visible after a failed retry.
- Reusing an idempotency key with a different payload silently returns the old transaction
  id instead of rejecting the conflict.

Required behaviour:

- The unique constraint and idempotency lookup are scoped to `(tenant_id, idempotency_key)`.
  Different tenants may reuse the same key independently.
- Posting a transaction (transaction row, all ledger entries, idempotency record) is a
  single atomic `BEGIN IMMEDIATE` transaction with busy handling/retries. Concurrent
  `record_invoice` calls for the same tenant/key/payload all return the same transaction
  id and create exactly one transaction and one set of entries (no unhandled SQLite errors).
- Replaying the same tenant/key with the same payload returns the original transaction id.
  Reusing the tenant/key with a different payload (changed invoice id or entries) raises
  `IdempotencyConflict` and writes nothing.
- `entries_for(txn_id)` returns entries in insertion order; `transaction_count(tenant_id)`
  and `idempotency_count(tenant_id)` report counts. Posting persists across `Ledger` reopen.

## 4. Config deep merge (`worker/config.py`)

Symptoms: after deploying `config/prod_override.json`, the worker's effective config lost
`retry.base_delay_ms`, `retry.jitter`, `retry.retry_on_status`, `tax.rounding`,
`tax.default_rate`, `ledger.currency_decimals`, and default jurisdictions `DE/JP/GB/FR`;
`load_config("prod")` performs a shallow top-level update that replaces entire nested
objects.

Required behaviour: `load_config(env, config_dir=None)` loads `defaults.json` and
deep-merges `{env}_override.json` when present. `deep_merge(base, override)` recursively
merges mappings, replaces scalars/lists, and mutates neither input. Returned configs are
independent copies. Effective prod values must match the list in `docs/runbook.md`
(`retry.max_attempts=6`, `retry.base_delay_ms=250`, `retry.max_delay_ms=12000`,
`retry.jitter=true`, `tax.rounding="half_even"`, US rate `0.0875` plus preserved
`DE=0.19`, `JP=0.10`, `GB=0.20`, `FR=0.20` and new `NY=0.08875`,
`ledger.db_path="/var/lib/billing/ledger.db"` with currency decimals intact, etc.).

## Notes

Files to inspect: `gateway/proxy.go`, `gateway/proxy_test.go`, `worker/config.py`,
`worker/currency.py`, `worker/billing.py`, `worker/ledger.py`, `migrations/*.sql`,
`config/*.json`, `docs/runbook.md`, `logs/incident-2026-03-08.log`. Run the visible checks:
`go test ./gateway/...` and `python3 worker/smoke_test.py`.
''',
    'config/defaults.json': r'''{
  "service": "billing-worker",
  "environment": "default",
  "http": {
    "listen_addr": "127.0.0.1:8080",
    "read_timeout_ms": 2500,
    "write_timeout_ms": 2500,
    "shutdown_grace_ms": 5000
  },
  "retry": {
    "max_attempts": 4,
    "base_delay_ms": 250,
    "max_delay_ms": 5000,
    "jitter": true,
    "retry_on_status": [429, 500, 502, 503, 504]
  },
  "tax": {
    "default_rate": "0.0",
    "rounding": "half_even",
    "jurisdictions": {
      "US": "0.0825",
      "DE": "0.19",
      "JP": "0.10",
      "GB": "0.20",
      "FR": "0.20"
    }
  },
  "ledger": {
    "db_path": "data/ledger.db",
    "busy_timeout_ms": 5000,
    "currency_decimals": {
      "USD": 2,
      "EUR": 2,
      "GBP": 2,
      "CHF": 2,
      "CAD": 2,
      "AUD": 2,
      "SEK": 2,
      "JPY": 0,
      "KRW": 0,
      "KWD": 3,
      "BHD": 3,
      "OMR": 3
    }
  },
  "billing": {
    "timezone": "America/New_York",
    "invoice_prefix": "INV",
    "period_days": 1,
    "max_lines_per_invoice": 500
  }
}
''',
    'config/prod_override.json': r'''{
  "environment": "prod",
  "retry": {
    "max_attempts": 6,
    "max_delay_ms": 12000
  },
  "tax": {
    "jurisdictions": {
      "US": "0.0875",
      "NY": "0.08875"
    }
  },
  "ledger": {
    "db_path": "/var/lib/billing/ledger.db",
    "busy_timeout_ms": 30000
  },
  "http": {
    "listen_addr": "0.0.0.0:8443"
  }
}
''',
    'docs/runbook.md': r'''# Billing Platform Runbook

This repository holds the billing platform's edge gateway, invoice worker, ledger
database schema, configuration, and operational documentation. It is a polyglot
monorepo: the Go module at the repository root contains the gateway package, and
the Python package under `worker/` holds the invoicing and ledger code.

## Repository layout

```
go.mod                          Go module `monorepo`
gateway/
  proxy.go                      HTTP edge proxy: forwarding, retries, backoff, pooling
  proxy_test.go                 Visible gateway tests
worker/
  __init__.py                   Python package marker
  config.py                     Layered configuration loading (defaults + env override)
  currency.py                   Currency metadata, Decimal conversion, half-even rounding
  billing.py                    Invoice totals, tax allocation, DST-aware billing windows
  ledger.py                     SQLite ledger with tenant-scoped idempotent posting
migrations/
  001_init.sql                  Core ledger tables and indexes
  004_idempotency.sql           Idempotency key table and uniqueness constraint
config/
  defaults.json                 Default runtime configuration for all environments
  prod_override.json            Production overrides layered on top of defaults
logs/
  incident-2026-03-08.log       Archived production incident logs (stderr/stdout samples)
docs/
  runbook.md                    This document
ISSUE.md                        Current engineering ticket with acceptance criteria
```

## Service overview

### Edge gateway (`gateway/proxy.go`)

The gateway is a reverse proxy in front of the billing API. Clients send invoice
and ledger requests to the gateway; it forwards them to an upstream HTTP service
and streams the response back. Upstream instances occasionally return 5xx during
rolling deploys or overload, so the gateway retries retryable failures:

* Retryable failures: transport/dial errors and upstream responses with status
  code >= 500.
* Non-retryable responses: every status below 500, including 4xx responses, are
  forwarded to the client with their original status, headers, and body.
* Retry attempts are bounded by `Config.Retries` (number of retries after the
  first attempt). When all attempts fail, the gateway returns 502 Bad Gateway.
* Request bodies are buffered so retries can replay the body.

Connection pooling is controlled through `Config.MaxIdleConns`,
`Config.MaxConnsPerHost`, and `Config.MaxIdleConns`. Production runs a tight pool
(`MaxConnsPerHost=1` in the reproduction harnesses) so that connection leaks
show up immediately as latency rather than as slow memory growth.

Retry delay policy (see `Proxy.Backoff`):

* Exponential growth starting from `Config.BaseDelay` for retry attempt 0, 1, 2...
* Hard capped at `Config.MaxDelay`; no attempt may ever compute a delay above
  this cap or overflow.
* Full jitter: each computed delay is random in `[0, min(MaxDelay, BaseDelay * 2^attempt)]`
  so that fleets of clients do not synchronize their retries.

The transport must return every upstream connection to the pool promptly.
Response bodies from upstream, including bodies of responses that will not be
forwarded (retryable 5xx), must be drained and closed on every path through the
handler. Leaving an upstream body unread pins the connection until the peer times
out; with a small pool this stalls all retries and subsequent requests.

### Billing worker

The worker computes invoices and posts them to the ledger. Monetary arithmetic
uses `decimal.Decimal` throughout. The only places binary floats are acceptable
are configuration parsing helpers that immediately convert via `repr`/`str`
into `Decimal`.

#### Currency math (`worker/currency.py`)

`CURRENCIES` maps ISO-4217 codes to minor-unit decimal digits (USD/EUR: 2, JPY: 0,
KWD: 3). All rounding uses banker's rounding (`ROUND_HALF_EVEN`): ties go to the
nearest even minor unit. Covered operations:

* `decimalize(value)` — safe conversion from int/str/float/Decimal.
* `quantize_amount(amount, currency)` — round to currency minor unit half-even.
* `to_minor_units(amount, currency)` / `from_minor_units(minor, currency)` —
  exact conversion between major-unit `Decimal` and integer minor units.
* `format_minor(minor, currency)` — display helper.

#### Invoicing (`worker/billing.py`)

`compute_invoice(lines, tax_rate, config=None)` returns an `InvoiceTotals` with
`TaxedLine` entries and per-currency dictionaries of integer minor-unit totals.

Rules:

1. Each line amount is quantized to its currency minor unit with half-even
   rounding, producing the line `subtotal_minor`.
2. Lines are grouped by currency. For each currency, the tax total is computed
   on the currency subtotal using `Decimal` arithmetic and quantized half-even
   to the currency minor unit.
3. The currency tax total is split across that currency's lines proportionally
   to their subtotals using largest remainder (`allocate_minor`): floor each
   exact share, then give leftover minor units to the largest fractional
   remainders, tie-breaking by lower line index. The allocated taxes must sum
   exactly to the currency tax total. Negative totals (credits) are handled
   symmetrically.
4. Currency totals: `subtotal_minor[c]`, `tax_minor[c]`, `total_minor[c]` for every
   currency present on the invoice.

`compute_invoice_for_jurisdiction(lines, jurisdiction, config=None)` looks up the
jurisdiction rate from configuration (`tax.jurisdictions`) and calls
`compute_invoice` with the effective config. An unknown jurisdiction raises
`KeyError`. If `config` is omitted, `load_config("prod")` is used.

#### Billing day windows (`worker/billing.py`)

Invoices are cut by local calendar days in the configured IANA time zone (prod
default `America/New_York`; the billing period is one local day).

* `local_day_window_utc(day, tz_name)` returns `(start_utc, end_utc)` for the
  half-open local day `[00:00 local day, 00:00 local next day)`.
* `billing_day_windows(start_day, days, tz_name)` returns consecutive windows.
* `window_duration_hours(start, end)` returns the elapsed hours.

On DST transition days a local day is 23 or 25 hours long. For
`America/New_York`:

* Spring forward (second Sunday of March, e.g. 2026-03-08): clocks jump from
  02:00 EST to 03:00 EDT. Local midnight on 2026-03-08 is 05:00Z and local
  midnight on 2026-03-09 is 04:00Z; the local day window is 23 hours
  (`[2026-03-08T05:00Z, 2026-03-09T04:00Z)`).
* Fall back (first Sunday of November, e.g. 2026-11-01): clocks repeat
  01:00-02:00. Local midnight on 2026-11-01 is 04:00Z and local midnight on
  2026-11-02 is 05:00Z; the local day window is 25 hours
  (`[2026-11-01T04:00Z, 2026-11-02T05:00Z)`).

Consecutive day windows must be contiguous (`end[n] == start[n+1]`) and must not
double-count or omit any hour. The hourly slices of a window are its partition
into 1-hour UTC intervals: 23 slices on a spring-forward day, 25 on a fall-back
day, 24 otherwise.

### Ledger (`worker/ledger.py`, `migrations/`)

The ledger stores integer minor-unit entries in SQLite (WAL mode). On startup
`Ledger.__init__` applies all `migrations/*.sql` files in name order, skipping
versions already recorded in `schema_migrations`.

Public API:

```python
ledger = Ledger(db_path)
txn_id = ledger.record_invoice(tenant_id, invoice_id, idempotency_key, entries)
entries = ledger.entries_for(txn_id)
count = ledger.transaction_count(tenant_id)
```

`entries` is a sequence of `LedgerEntry(account, amount_minor, currency)`.

Idempotency contract:

* Keys are scoped to a tenant. `(tenant_id, idempotency_key)` is unique; the same
  key used by two different tenants is allowed and refers to two independent
  invoices.
* Retrying `record_invoice` with the same `(tenant_id, idempotency_key)` and the
  same payload (invoice id + entries) returns the original transaction id and
  does not create additional transactions or entries.
* Reusing an existing `(tenant_id, idempotency_key)` with a different payload
  raises `IdempotencyConflict`.
* Posting must be atomic and safe under concurrent retries from multiple
  worker threads/processes sharing one SQLite database file: exactly one
  transaction and its entries are committed, every concurrent caller receives
  the same transaction id, and no partial transaction (entries without an
  idempotency record or vice versa) can be observed.

Relevant schema files:

* `migrations/001_init.sql` — `ledger_transactions`, `ledger_entries`, `invoices`,
  `tenants` and their indexes.
* `migrations/004_idempotency.sql` — `idempotency_keys` table storing
  `request_hash`, `response_json` (the transaction id), timestamps, and the
  uniqueness constraint.

### Configuration (`worker/config.py`, `config/*.json`)

Configuration is layered:

1. `config/defaults.json` — full default tree.
2. `config/<env>_override.json` — environment-specific overrides (e.g.
   `prod_override.json` for `env="prod"`).

`load_config(env="prod", config_dir=None)` loads defaults, then deep-merges the
override file when present. Deep merge means nested JSON objects merge
recursively: overriding `retry.max_attempts` must preserve `retry.base_delay_ms`,
`retry.jitter`, and `retry.retry_on_status`; overriding `tax.jurisdictions.US`
must preserve `DE`, `JP`, `GB`, and `FR`; overriding `ledger.db_path` must
preserve `ledger.currency_decimals`. Scalars and lists replace the corresponding
base value. The returned config must be safe to mutate without affecting later
`load_config` calls.

Expected effective values in `prod` (defaults merged with `prod_override.json`):

* `environment == "prod"`
* `retry.max_attempts == 6`, `retry.base_delay_ms == 250`,
  `retry.max_delay_ms == 12000`, `retry.jitter == true`,
  `retry.retry_on_status == [429, 500, 502, 503, 504]`
* `tax.default_rate == "0.0"`, `tax.rounding == "half_even"`,
  `tax.jurisdictions == {"US": "0.0875", "DE": "0.19", "JP": "0.10", "GB": "0.20", "FR": "0.20", "NY": "0.08875"}`
* `ledger.db_path == "/var/lib/billing/ledger.db"`, `ledger.busy_timeout_ms == 30000`,
  `ledger.currency_decimals` intact for all currencies
* `http.listen_addr == "0.0.0.0:8443"` with default timeouts intact

## Testing

* Go gateway tests: `go test -race ./gateway/...` from the repository root.
* Worker smoke checks: `python3 worker/smoke_test.py`.
* The hidden grader runs the Go gateway under the race detector plus an
  end-to-end Python integration suite covering DST windows, exact minor-unit
  multi-currency tax allocation, concurrent idempotent ledger posting, config
  deep-merge precedence, and gateway retry/backoff/pool behaviour.

## Incident history references

`logs/incident-2026-03-08.log` contains the archived incident transcript from
the March 2026 billing outage: gateway connection pool saturation and retry
storms during an upstream deploy, a spring-forward DST boundary double-charge,
tax allocation rounding drift on multi-currency invoices, configuration drift
after deploying the production override, and ledger idempotency failures under
concurrent retries. The log is evidence only; the contracts above and in
`ISSUE.md` define the required behaviour.
''',
    'gateway/proxy.go': r'''// Package gateway implements the edge HTTP proxy in front of the billing API.
//
// The proxy forwards requests to a single upstream service, retries transient
// failures (transport errors and 5xx responses) with bounded exponential
// backoff plus jitter, and streams non-5xx responses back to the client.
package gateway

import (
	"bytes"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// Config configures a Proxy. Zero values are replaced with sensible defaults.
type Config struct {
	// UpstreamURL is the base URL of the upstream service, e.g. "http://127.0.0.1:9000".
	UpstreamURL string
	// MaxIdleConns is the maximum number of idle upstream connections kept in the pool.
	MaxIdleConns int
	// MaxConnsPerHost limits total upstream connections per host (0 = unlimited).
	MaxConnsPerHost int
	// Retries is the number of retries after the initial attempt.
	Retries int
	// BaseDelay is the base exponential backoff delay for the first retry.
	BaseDelay time.Duration
	// MaxDelay is the hard upper bound for any computed backoff delay.
	MaxDelay time.Duration
}

func (c Config) withDefaults() Config {
	if c.MaxIdleConns <= 0 {
		c.MaxIdleConns = 32
	}
	if c.Retries < 0 {
		c.Retries = 0
	}
	if c.Retries == 0 {
		c.Retries = 2
	}
	if c.BaseDelay <= 0 {
		c.BaseDelay = 50 * time.Millisecond
	}
	if c.MaxDelay <= 0 {
		c.MaxDelay = 2 * time.Second
	}
	if c.MaxDelay < c.BaseDelay {
		c.MaxDelay = c.BaseDelay
	}
	return c
}

// Proxy is an http.Handler that forwards requests to an upstream service.
type Proxy struct {
	cfg       Config
	upstream  *url.URL
	transport *http.Transport
	client    *http.Client
	randMu    sync.Mutex
	rng       *rand.Rand
}

// NewProxy constructs a Proxy for cfg.UpstreamURL.
func NewProxy(cfg Config) (*Proxy, error) {
	cfg = cfg.withDefaults()
	if strings.TrimSpace(cfg.UpstreamURL) == "" {
		return nil, fmt.Errorf("gateway: UpstreamURL is required")
	}
	u, err := url.Parse(cfg.UpstreamURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("gateway: invalid UpstreamURL %q", cfg.UpstreamURL)
	}
	tr := &http.Transport{
		MaxIdleConns:        cfg.MaxIdleConns,
		MaxIdleConnsPerHost: cfg.MaxIdleConns,
		MaxConnsPerHost:     cfg.MaxConnsPerHost,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}
	return &Proxy{
		cfg:       cfg,
		upstream:  u,
		transport: tr,
		client:    &http.Client{Transport: tr},
		rng:       rand.New(rand.NewSource(time.Now().UnixNano())),
	}, nil
}

// Close releases idle upstream connections.
func (p *Proxy) Close() {
	if p.transport != nil {
		p.transport.CloseIdleConnections()
	}
}

func (p *Proxy) randInt63n(n int64) int64 {
	p.randMu.Lock()
	defer p.randMu.Unlock()
	return p.rng.Int63n(n)
}

// Backoff returns the delay to wait before the retry for the given zero-based
// retry attempt (exponential, starting from BaseDelay).
func (p *Proxy) Backoff(attempt int) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	return time.Duration(p.cfg.BaseDelay) << uint(attempt)
}

// ServeHTTP forwards r to the upstream and writes the upstream response.
//
// Retryable failures are transport errors and 5xx responses; request bodies
// are buffered so every attempt can replay the body. When all attempts fail,
// the proxy responds with 502 Bad Gateway.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "gateway: failed to read request body", http.StatusBadRequest)
		return
	}
	attempts := p.cfg.Retries + 1
	if attempts < 1 {
		attempts = 1
	}
	lastErr := error(nil)
	for attempt := 0; attempt < attempts; attempt++ {
		if attempt > 0 {
			delay := p.Backoff(attempt - 1)
			if delay > 0 {
				timer := time.NewTimer(delay)
				select {
				case <-r.Context().Done():
					timer.Stop()
					return
				case <-timer.C:
				}
			}
			if err := r.Context().Err(); err != nil {
				return
			}
		}
		req, err := p.newUpstreamRequest(r, body)
		if err != nil {
			lastErr = err
			continue
		}
		resp, err := p.client.Do(req)
		if err != nil {
			lastErr = err
			if r.Context().Err() != nil {
				return
			}
			continue
		}
		if resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("upstream status %d", resp.StatusCode)
			continue
		}
		if resp.StatusCode >= 400 {
			w.WriteHeader(resp.StatusCode)
			return
		}
		// Successful responses are forwarded.
		copyHeader(w.Header(), resp.Header)
		w.WriteHeader(resp.StatusCode)
		_, copyErr := io.Copy(w, resp.Body)
		resp.Body.Close()
		if copyErr != nil {
			return
		}
		return
	}
	if lastErr != nil {
		http.Error(w, "gateway: upstream unavailable", http.StatusBadGateway)
		return
	}
	http.Error(w, "gateway: no attempts made", http.StatusBadGateway)
}

func (p *Proxy) newUpstreamRequest(orig *http.Request, body []byte) (*http.Request, error) {
	target := *p.upstream
	target.Path = joinURLPath(p.upstream.Path, orig.URL.Path)
	target.RawPath = ""
	target.RawQuery = orig.URL.RawQuery
	var reader io.Reader
	if len(body) > 0 {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(orig.Context(), orig.Method, target.String(), reader)
	if err != nil {
		return nil, err
	}
	copyHeader(req.Header, orig.Header)
	req.Header.Del("Connection")
	req.Header.Del("Keep-Alive")
	req.Header.Del("Proxy-Authenticate")
	req.Header.Del("Proxy-Authorization")
	req.Header.Del("Te")
	req.Header.Del("Trailer")
	req.Header.Del("Transfer-Encoding")
	req.Header.Del("Upgrade")
	req.Host = p.upstream.Host
	req.ContentLength = int64(len(body))
	return req, nil
}

func copyHeader(dst, src http.Header) {
	for k, vv := range src {
		for _, v := range vv {
			dst.Add(k, v)
		}
	}
}

func joinURLPath(base, path string) string {
	aslash := strings.HasSuffix(base, "/")
	bslash := strings.HasPrefix(path, "/")
	switch {
	case aslash && bslash:
		return base + path[1:]
	case !aslash && !bslash:
		return base + "/" + path
	default:
		return base + path
	}
}
''',
    'gateway/proxy_test.go': r'''package gateway_test

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"monorepo/gateway"
)

func TestBasicForward(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/ping" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("X-Upstream", "yes")
		io.WriteString(w, "pong")
	}))
	defer upstream.Close()
	p, err := gateway.NewProxy(gateway.Config{UpstreamURL: upstream.URL, Retries: 1, BaseDelay: time.Millisecond, MaxDelay: 5 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	srv := httptest.NewServer(p)
	defer srv.Close()
	resp, err := http.Get(srv.URL + "/v1/ping")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 || string(body) != "pong" || resp.Header.Get("X-Upstream") != "yes" {
		t.Fatalf("basic forward: status=%d body=%q header=%q", resp.StatusCode, body, resp.Header.Get("X-Upstream"))
	}
}

func TestNon200ResponseBodyForwarded(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		io.WriteString(w, `{"error":"missing"}`)
	}))
	defer upstream.Close()
	p, err := gateway.NewProxy(gateway.Config{UpstreamURL: upstream.URL, Retries: 1, BaseDelay: time.Millisecond, MaxDelay: 5 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	srv := httptest.NewServer(p)
	defer srv.Close()
	resp, err := http.Get(srv.URL + "/nope")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 404 || string(body) != `{"error":"missing"}` {
		t.Fatalf("non-200 forward: status=%d body=%q", resp.StatusCode, body)
	}
}

func TestRetryThenSuccess(t *testing.T) {
	var hits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&hits, 1)
		if n < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			io.WriteString(w, strings.Repeat("busy ", 20))
			return
		}
		io.WriteString(w, "recovered")
	}))
	defer upstream.Close()
	p, err := gateway.NewProxy(gateway.Config{UpstreamURL: upstream.URL, Retries: 2, BaseDelay: time.Millisecond, MaxDelay: 4 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	srv := httptest.NewServer(p)
	defer srv.Close()
	resp, err := http.Get(srv.URL + "/flaky")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 || string(body) != "recovered" {
		t.Fatalf("retry: status=%d body=%q hits=%d", resp.StatusCode, body, hits)
	}
}

func TestBackoffBoundedAndJittered(t *testing.T) {
	p, err := gateway.NewProxy(gateway.Config{
		UpstreamURL: "http://127.0.0.1:1",
		BaseDelay:   2 * time.Millisecond,
		MaxDelay:    50 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	seen := map[time.Duration]bool{}
	for i := 0; i < 200; i++ {
		d := p.Backoff(0)
		if d < 0 || d > 2*time.Millisecond {
			t.Fatalf("attempt 0 backoff %v out of [0, 2ms]", d)
		}
		seen[d] = true
	}
	if len(seen) < 2 {
		t.Fatalf("backoff appears to have no jitter: %v", seen)
	}
	for i := 0; i < 100; i++ {
		if d := p.Backoff(20); d < 0 || d > 50*time.Millisecond {
			t.Fatalf("attempt 20 backoff %v exceeds cap 50ms", d)
		}
	}
}
''',
    'go.mod': r'''module monorepo

go 1.21
''',
    'logs/incident-2026-03-08.log': r'''# Billing platform incident archive
# Collected from stdout/stderr of gateway, billing-worker, ledger-sync and edge-proxy pods.
# Hosts are anonymized; times are UTC unless suffixed with a local offset.
# Collection window: 2026-03-07T22:00:00Z .. 2026-03-10T06:00:00Z
# Related runbooks: docs/runbook.md

2026-03-07T22:00:00Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_7712 req=req-0d1e2f3a0000 status=201 upstream_ms=46 client_ms=215 pool_idle=7 pool_active=4
2026-03-07T22:00:37Z billing INFO  invoice_computed tenant=ten_3310 invoice=INV-2026-9803 jurisdiction=JP lines=9 currency=EUR tax_minor=581 total_minor=30208 elapsed_ms=19
2026-03-07T22:01:14Z gateway INFO  http_request method=GET path=/v1/invoices/ten_0148 req=req-f6a7b8c90002 status=200 upstream_ms=4 client_ms=106 pool_idle=5 pool_active=4
2026-03-07T22:01:51Z billing DEBUG retry_scheduler task=post_invoice attempt=3 next_delay_ms=395 tenant=ten_1088
2026-03-07T22:02:28Z billing INFO  invoice_computed tenant=ten_1088 invoice=INV-2026-9426 jurisdiction=JP lines=2 currency=JPY tax_minor=679 total_minor=28319 elapsed_ms=49
2026-03-07T22:03:05Z billing DEBUG retry_scheduler task=post_invoice attempt=3 next_delay_ms=765 tenant=ten_2301
2026-03-07T22:03:42Z gateway INFO  http_request method=GET path=/v1/invoices/ten_7712 req=req-7d0e4f560006 status=200 upstream_ms=71 client_ms=115 pool_idle=5 pool_active=6
2026-03-07T22:04:19Z ledger INFO  record_invoice tenant=ten_0042 idem_key=retry-683892 invoice=INV-2026-9714 entries=3 committed_ms=6
2026-03-07T22:04:56Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_9034 req=req-f6a7b8c90008 status=201 upstream_ms=116 client_ms=103 pool_idle=5 pool_active=4
2026-03-07T22:05:33Z gateway INFO  http_request method=GET path=/v1/invoices/ten_0042 req=req-3e5f6a7b0009 status=200 upstream_ms=54 client_ms=54 pool_idle=7 pool_active=5
2026-03-07T22:06:10Z gateway INFO  http_request method=GET path=/v1/invoices/ten_2301 req=req-1a8b9c0d000a status=200 upstream_ms=47 client_ms=105 pool_idle=1 pool_active=6
2026-03-07T22:06:47Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0042 req=req-3e5f6a7b000b status=201 upstream_ms=34 client_ms=189 pool_idle=12 pool_active=0
2026-03-07T22:07:24Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0042 req=req-0d1e2f3a000c status=201 upstream_ms=47 client_ms=111 pool_idle=9 pool_active=6
2026-03-07T22:08:01Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_9034 req=req-3e5f6a7b000d status=201 upstream_ms=119 client_ms=129 pool_idle=10 pool_active=6
2026-03-07T22:08:38Z ledger DEBUG sqlite journal_mode=wal busy_timeout_ms=30000 db=/var/lib/billing/ledger.db connections_open=1
2026-03-07T22:09:15Z billing INFO  invoice_computed tenant=ten_2301 invoice=INV-2026-9458 jurisdiction=NY lines=9 currency=EUR tax_minor=13 total_minor=34401 elapsed_ms=55
2026-03-07T22:09:52Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-3e5f6a7b0010 status=201 upstream_ms=78 client_ms=36 pool_idle=7 pool_active=4
2026-03-07T22:10:29Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-1a8b9c0d0011 status=201 upstream_ms=127 client_ms=164 pool_idle=7 pool_active=1
2026-03-07T22:11:06Z gateway INFO  http_request method=GET path=/v1/invoices/ten_0148 req=req-3e5f6a7b0012 status=200 upstream_ms=83 client_ms=68 pool_idle=3 pool_active=4
2026-03-07T22:11:43Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0042 req=req-9f3a2b1c0013 status=201 upstream_ms=48 client_ms=151 pool_idle=7 pool_active=5
2026-03-07T22:12:20Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-3e5f6a7b0014 status=201 upstream_ms=49 client_ms=167 pool_idle=4 pool_active=5
2026-03-07T22:12:57Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-3e5f6a7b0015 status=201 upstream_ms=105 client_ms=132 pool_idle=3 pool_active=0
2026-03-07T22:13:34Z billing DEBUG retry_scheduler task=post_invoice attempt=1 next_delay_ms=421 tenant=ten_2301
2026-03-07T22:14:11Z ledger INFO  record_invoice tenant=ten_9034 idem_key=retry-524744 invoice=INV-2026-3836 entries=6 committed_ms=5
2026-03-07T22:14:48Z ledger INFO  record_invoice tenant=ten_0042 idem_key=retry-551813 invoice=INV-2026-1176 entries=3 committed_ms=33
2026-03-07T22:15:25Z gateway INFO  http_request method=GET path=/v1/invoices/ten_7712 req=req-1a8b9c0d0019 status=200 upstream_ms=73 client_ms=26 pool_idle=3 pool_active=2
2026-03-07T22:16:02Z billing INFO  invoice_computed tenant=ten_0148 invoice=INV-2026-2821 jurisdiction=GB lines=9 currency=KWD tax_minor=293 total_minor=65619 elapsed_ms=5
2026-03-07T22:16:39Z billing DEBUG retry_scheduler task=post_invoice attempt=3 next_delay_ms=352 tenant=ten_2301
2026-03-07T22:17:16Z billing INFO  invoice_computed tenant=ten_1088 invoice=INV-2026-9188 jurisdiction=NY lines=5 currency=KWD tax_minor=581 total_minor=15366 elapsed_ms=24
2026-03-07T22:17:53Z billing DEBUG retry_scheduler task=post_invoice attempt=3 next_delay_ms=583 tenant=ten_0042
2026-03-07T22:18:30Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0042 req=req-1a8b9c0d001e status=201 upstream_ms=92 client_ms=120 pool_idle=9 pool_active=2
2026-03-07T22:19:07Z gateway INFO  http_request method=GET path=/v1/invoices/ten_1088 req=req-4b5c6d7e001f status=200 upstream_ms=31 client_ms=61 pool_idle=4 pool_active=2
2026-03-07T22:19:44Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-1a8b9c0d0020 status=201 upstream_ms=59 client_ms=36 pool_idle=2 pool_active=4
2026-03-07T22:20:21Z ledger INFO  record_invoice tenant=ten_9034 idem_key=retry-100690 invoice=INV-2026-7263 entries=6 committed_ms=6
2026-03-07T22:20:58Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_7712 req=req-0d1e2f3a0022 status=201 upstream_ms=85 client_ms=179 pool_idle=8 pool_active=1
2026-03-07T22:21:35Z gateway INFO  http_request method=GET path=/v1/invoices/ten_1088 req=req-f6a7b8c90023 status=200 upstream_ms=64 client_ms=99 pool_idle=12 pool_active=0
2026-03-07T22:22:12Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-4b5c6d7e0024 status=201 upstream_ms=80 client_ms=158 pool_idle=3 pool_active=6
2026-03-07T22:22:49Z ledger DEBUG sqlite journal_mode=wal busy_timeout_ms=30000 db=/var/lib/billing/ledger.db connections_open=3
2026-03-07T22:23:26Z ledger DEBUG sqlite journal_mode=wal busy_timeout_ms=30000 db=/var/lib/billing/ledger.db connections_open=2
2026-03-07T22:24:03Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_0148 req=req-4b5c6d7e0027 status=201 upstream_ms=84 client_ms=43 pool_idle=7 pool_active=1
2026-03-07T22:24:40Z gateway INFO  http_request method=GET path=/v1/invoices/ten_3310 req=req-9f3a2b1c0028 status=200 upstream_ms=28 client_ms=44 pool_idle=1 pool_active=1
2026-03-07T22:25:17Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_9034 req=req-7d0e4f560029 status=201 upstream_ms=121 client_ms=115 pool_idle=4 pool_active=4
2026-03-07T22:25:54Z gateway INFO  http_request method=GET path=/v1/invoices/ten_0042 req=req-1a8b9c0d002a status=200 upstream_ms=49 client_ms=102 pool_idle=0 pool_active=6
2026-03-07T22:26:31Z ledger INFO  record_invoice tenant=ten_9034 idem_key=retry-504300 invoice=INV-2026-8320 entries=4 committed_ms=27
2026-03-07T22:27:08Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_3310 req=req-1a8b9c0d002c status=201 upstream_ms=104 client_ms=215 pool_idle=7 pool_active=4
2026-03-07T22:27:45Z gateway INFO  http_request method=GET path=/v1/invoices/ten_3310 req=req-0d1e2f3a002d status=200 upstream_ms=39 client_ms=24 pool_idle=0 pool_active=3
2026-03-07T22:28:22Z billing INFO  invoice_computed tenant=ten_1088 invoice=INV-2026-2249 jurisdiction=DE lines=2 currency=EUR tax_minor=888 total_minor=24146 elapsed_ms=6
2026-03-07T22:28:59Z billing INFO  invoice_computed tenant=ten_0042 invoice=INV-2026-8444 jurisdiction=US lines=2 currency=USD tax_minor=813 total_minor=65843 elapsed_ms=23
2026-03-07T22:29:36Z ledger INFO  record_invoice tenant=ten_0148 idem_key=retry-789125 invoice=INV-2026-3167 entries=5 committed_ms=7
2026-03-07T22:30:13Z ledger INFO  record_invoice tenant=ten_9034 idem_key=retry-924626 invoice=INV-2026-2873 entries=4 committed_ms=31
2026-03-07T22:30:50Z gateway INFO  http_request method=GET path=/v1/invoices/ten_0042 req=req-4b5c6d7e0032 status=200 upstream_ms=13 client_ms=68 pool_idle=5 pool_active=4
2026-03-07T22:31:27Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_1088 req=req-4b5c6d7e0033 status=201 upstream_ms=135 client_ms=72 pool_idle=7 pool_active=5
2026-03-07T22:32:04Z ledger DEBUG sqlite journal_mode=wal busy_timeout_ms=30000 db=/var/lib/billing/ledger.db connections_open=4
2026-03-07T22:32:41Z gateway INFO  http_request method=POST path=/v1/invoices tenant=ten_1088 req=req-0d1e2f3a0035 status=201 upstream_ms=139 client_ms=195 pool_idle=1 pool_active=0
2026-03-07T22:33:18Z gateway INFO  http_request method=GET path=/v1/invoices/ten_7712 req=req-f6a7b8c90036 status=200 upstream_ms=82 client_ms=48 pool_idle=11 pool_active=0

### 2026-03-08 04:30 UTC — gateway upstream instability begins (upstream rolling deploy)
2026-03-08T04:00:00Z gateway WARN  upstream_retry req=req-4b5c6d7e0000 attempt=2 upstream_status=503 delay_ms=16000 jitter=false max_delay_ms=12000 delay_exceeds_cap=True pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:00:01Z gateway WARN  dial_wait req=req-4b5c6d7e0000 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=11584 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:00:19Z gateway WARN  upstream_retry req=req-f6a7b8c90001 attempt=3 upstream_status=503 delay_ms=2000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:00:38Z gateway INFO  http_request method=POST path=/v1/invoices req=req-f6a7b8c90002 status=200 upstream_ms=38 pool_idle=0 pool_active=7
2026-03-08T04:00:57Z gateway INFO  http_request method=POST path=/v1/invoices req=req-9f3a2b1c0003 status=200 upstream_ms=39 pool_idle=1 pool_active=1
2026-03-08T04:01:16Z gateway WARN  upstream_retry req=req-4b5c6d7e0004 attempt=1 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:01:35Z gateway WARN  upstream_retry req=req-9f3a2b1c0005 attempt=3 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:01:54Z gateway WARN  upstream_retry req=req-3e5f6a7b0006 attempt=1 upstream_status=502 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:01:55Z gateway WARN  dial_wait req=req-3e5f6a7b0006 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=6927 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:02:13Z gateway INFO  http_request method=POST path=/v1/invoices req=req-3e5f6a7b0007 status=200 upstream_ms=83 pool_idle=1 pool_active=1
2026-03-08T04:02:32Z gateway WARN  upstream_retry req=req-4b5c6d7e0008 attempt=3 upstream_status=503 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:02:51Z gateway INFO  http_request method=POST path=/v1/invoices req=req-3e5f6a7b0009 status=200 upstream_ms=102 pool_idle=2 pool_active=7
2026-03-08T04:03:10Z gateway WARN  upstream_retry req=req-9f3a2b1c000a attempt=2 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:03:11Z gateway WARN  dial_wait req=req-9f3a2b1c000a transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=1823 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:03:29Z gateway WARN  upstream_retry req=req-1a8b9c0d000b attempt=2 upstream_status=502 delay_ms=1000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:03:48Z gateway WARN  upstream_retry req=req-f6a7b8c9000c attempt=3 upstream_status=502 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:04:07Z gateway WARN  upstream_retry req=req-1a8b9c0d000d attempt=2 upstream_status=503 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:04:26Z gateway WARN  upstream_retry req=req-f6a7b8c9000e attempt=2 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:04:45Z gateway WARN  upstream_retry req=req-3e5f6a7b000f attempt=1 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:04:46Z gateway WARN  dial_wait req=req-3e5f6a7b000f transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=7149 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:05:04Z gateway INFO  http_request method=POST path=/v1/invoices req=req-f6a7b8c90010 status=200 upstream_ms=35 pool_idle=1 pool_active=6
2026-03-08T04:05:23Z gateway WARN  upstream_retry req=req-3e5f6a7b0011 attempt=2 upstream_status=503 delay_ms=16000 jitter=false max_delay_ms=12000 delay_exceeds_cap=True pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:05:24Z gateway WARN  dial_wait req=req-3e5f6a7b0011 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=27063 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:05:42Z gateway WARN  upstream_retry req=req-9f3a2b1c0012 attempt=3 upstream_status=502 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:05:43Z gateway WARN  dial_wait req=req-9f3a2b1c0012 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=8127 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:06:01Z gateway WARN  upstream_retry req=req-b2c3d4e50013 attempt=1 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:06:02Z gateway WARN  dial_wait req=req-b2c3d4e50013 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=29752 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:06:20Z gateway WARN  upstream_retry req=req-1a8b9c0d0014 attempt=2 upstream_status=503 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:06:39Z gateway WARN  upstream_retry req=req-9f3a2b1c0015 attempt=1 upstream_status=503 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:06:40Z gateway WARN  dial_wait req=req-9f3a2b1c0015 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=22066 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:06:58Z gateway WARN  upstream_retry req=req-9f3a2b1c0016 attempt=3 upstream_status=502 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:06:59Z gateway WARN  dial_wait req=req-9f3a2b1c0016 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=15546 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:07:17Z gateway WARN  upstream_retry req=req-3e5f6a7b0017 attempt=1 upstream_status=503 delay_ms=2000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:07:36Z gateway WARN  upstream_retry req=req-3e5f6a7b0018 attempt=2 upstream_status=503 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:07:37Z gateway WARN  dial_wait req=req-3e5f6a7b0018 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=29467 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:07:55Z gateway INFO  http_request method=POST path=/v1/invoices req=req-b2c3d4e50019 status=200 upstream_ms=32 pool_idle=1 pool_active=4
2026-03-08T04:08:14Z gateway WARN  upstream_retry req=req-1a8b9c0d001a attempt=3 upstream_status=503 delay_ms=2000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:08:33Z gateway WARN  upstream_retry req=req-1a8b9c0d001b attempt=3 upstream_status=503 delay_ms=1000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:08:52Z gateway WARN  upstream_retry req=req-4b5c6d7e001c attempt=1 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:09:11Z gateway WARN  upstream_retry req=req-9f3a2b1c001d attempt=1 upstream_status=503 delay_ms=1000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:09:30Z gateway WARN  upstream_retry req=req-f6a7b8c9001e attempt=3 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:09:31Z gateway WARN  dial_wait req=req-f6a7b8c9001e transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=28324 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:09:49Z gateway WARN  upstream_retry req=req-f6a7b8c9001f attempt=1 upstream_status=503 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:10:08Z gateway WARN  upstream_retry req=req-7d0e4f560020 attempt=3 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:10:09Z gateway WARN  dial_wait req=req-7d0e4f560020 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=25219 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:10:27Z gateway WARN  upstream_retry req=req-4b5c6d7e0021 attempt=2 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:10:28Z gateway WARN  dial_wait req=req-4b5c6d7e0021 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=16187 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:10:46Z gateway WARN  upstream_retry req=req-3e5f6a7b0022 attempt=3 upstream_status=503 delay_ms=16000 jitter=false max_delay_ms=12000 delay_exceeds_cap=True pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:11:05Z gateway WARN  upstream_retry req=req-b2c3d4e50023 attempt=2 upstream_status=503 delay_ms=1000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:11:06Z gateway WARN  dial_wait req=req-b2c3d4e50023 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=16662 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:11:24Z gateway WARN  upstream_retry req=req-7d0e4f560024 attempt=1 upstream_status=503 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:11:43Z gateway WARN  upstream_retry req=req-b2c3d4e50025 attempt=1 upstream_status=503 delay_ms=500 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:11:44Z gateway WARN  dial_wait req=req-b2c3d4e50025 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=13766 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:12:02Z gateway WARN  upstream_retry req=req-b2c3d4e50026 attempt=1 upstream_status=502 delay_ms=2000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:12:21Z gateway WARN  upstream_retry req=req-0d1e2f3a0027 attempt=3 upstream_status=503 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:12:40Z gateway WARN  upstream_retry req=req-3e5f6a7b0028 attempt=1 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:12:41Z gateway WARN  dial_wait req=req-3e5f6a7b0028 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=28521 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:12:59Z gateway WARN  upstream_retry req=req-4b5c6d7e0029 attempt=1 upstream_status=503 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:13:00Z gateway WARN  dial_wait req=req-4b5c6d7e0029 transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=13057 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:13:18Z gateway WARN  upstream_retry req=req-7d0e4f56002a attempt=1 upstream_status=503 delay_ms=250 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:13:19Z gateway WARN  dial_wait req=req-7d0e4f56002a transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=21168 reason="no idle connection: previous upstream response body was never returned to the pool"
2026-03-08T04:13:37Z gateway WARN  upstream_retry req=req-f6a7b8c9002b attempt=1 upstream_status=503 delay_ms=4000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:13:56Z gateway WARN  upstream_retry req=req-1a8b9c0d002c attempt=2 upstream_status=502 delay_ms=8000 jitter=false max_delay_ms=12000 delay_exceeds_cap=False pool_idle=0 pool_active=8 waiting_for_conn=1
2026-03-08T04:13:57Z gateway WARN  dial_wait req=req-1a8b9c0d002c transport_max_conns_per_host=1 transport_max_idle_conns=1 waited_ms=20444 reason="no idle connection: previous upstream response body was never returned to the pool"

### 2026-03-08 05:05 UTC — connection pool exhaustion alerts
2026-03-08T04:05:00Z alerting WARN  alertname=GatewayPoolSaturation severity=critical summary="upstream connection pool exhausted, requests queuing" max_conns_per_host=1 active=1 idle=0 waiting=37
2026-03-08T04:07:00Z alerting WARN  alertname=GatewayRetryStorm severity=warning summary="retry delays observed above configured cap" observed_max_delay_ms=64000 configured_max_delay_ms=12000
2026-03-08T04:09:00Z alerting WARN  alertname=GatewayP99Latency severity=warning summary="p99 client latency elevated due to dial waits" p99_ms=29980
2026-03-08T04:11:00Z alerting WARN  alertname=UpstreamBodyLeak severity=critical summary="upstream response bodies left unread on 503 and non-200 paths; connections not reused" leak_evidence="netstat ESTABLISHED to upstream grows while pool_idle stays 0"
2026-03-08T04:13:00Z alerting WARN  alertname=GatewayNoJitter severity=info summary="retry backoff distribution has zero variance in production; all clients synchronized"

### 2026-03-08 05:00-06:30 UTC — billing day-boundary investigation (America/New_York DST spring forward)
2026-03-08T05:00:00Z billing billing WARN  window_computed tz=America/New_York local_day=2026-03-08 start_utc=2026-03-08T05:00:00Z end_utc=2026-03-09T05:00:00Z duration_hours=24.0 expected_hours_local_day=23
2026-03-08T05:04:00Z billing billing WARN  window_overlap day=2026-03-08 window=[2026-03-08T05:00Z,2026-03-09T05:00Z) next_day=2026-03-09 window=[2026-03-09T05:00Z,2026-03-10T05:00Z) note="local midnight 2026-03-09 is 04:00Z (EDT), not 05:00Z"
2026-03-08T05:08:00Z billing billing WARN  double_charge_detected invoice=INV-2026-4812 tenant=ten_0148 slice=2026-03-09T00:00-01:00 local counted_by_day=2026-03-08_and_2026-03-09
2026-03-08T05:12:00Z billing billing ERROR invoice_period_validation tenant=ten_1088 expected_end=2026-03-09T04:00:00Z computed_end=2026-03-09T05:00:00Z delta_minutes=60 status=retry_scheduled
2026-03-08T05:16:00Z billing billing INFO  dst_transition_detected tz=America/New_York date=2026-03-08 transition="02:00 EST -> 03:00 EDT" local_day_hours=23
2026-03-08T05:20:00Z billing billing WARN  hourly_slice_check day=2026-03-08 emitted_slices=24 local_hour_boundaries=23 last_slice_utc=2026-03-09T04:00Z-05:00Z label="01:00-02:00 local" duplicate_of_next_day_slice=true

### 2026-03-08 06:40 UTC — tax allocation and rounding discrepancies (multi-currency)
2026-03-08T05:30:00Z billing WARN  tax_split_mismatch invoice=INV-2026-5107 tenant=ten_0042 currency=USD subtotal_minor=300 tax_total_minor=100 allocated_line_taxes=[33,33,33] allocated_sum=99 ledger_expected=100 delta_minor=1
2026-03-08T05:31:35Z billing WARN  tax_split_mismatch invoice=INV-2026-5122 tenant=ten_2301 currency=USD subtotal_minor=3268 tax_total_minor=163 allocated_line_taxes=[13,50,100] allocated_sum=163 status=ok_largest_remainder displacement="line2 +0.12 line3 +0.24"
2026-03-08T05:33:10Z billing WARN  rounding_drift invoice=INV-2026-5130 tenant=ten_3310 currency=USD input=2.675 expected_minor=268 computed_minor=267 note="float scaling lost 1 minor unit"
2026-03-08T05:34:45Z billing WARN  rounding_drift invoice=INV-2026-5131 tenant=ten_3310 currency=KWD input=1.2345 expected_minor=1234 computed_minor=1235 note="half-even required"
2026-03-08T05:36:20Z billing WARN  rounding_drift invoice=INV-2026-5132 tenant=ten_7712 currency=JPY input=100.5 expected_minor=100 computed_minor=101 note="halves must round to even minor unit"
2026-03-08T05:37:55Z billing ERROR ledger_check_failed invoice=INV-2026-5140 tenant=ten_0148 currency=EUR note="line_tax_sum 1998 != invoice_tax_minor 2000"
2026-03-08T05:39:30Z billing INFO  multi_currency_invoice invoice=INV-2026-5155 tenant=ten_1088 currencies=USD,EUR,JPY,KWD lines=7 subtotal_by_currency=USD:3028,EUR:345,JPY:10000,KWD:1234

### 2026-03-08 07:10 UTC — configuration drift observed after prod deploy
2026-03-08T06:00:00Z billing WARN  config_effective env=prod retry={"max_attempts":6,"max_delay_ms":12000} missing_keys=["retry.base_delay_ms","retry.jitter","retry.retry_on_status"]
2026-03-08T06:01:00Z billing WARN  config_effective env=prod tax={"jurisdictions":{"US":"0.0875","NY":"0.08875"}} missing_keys=["tax.default_rate","tax.rounding","tax.jurisdictions.DE","tax.jurisdictions.JP","tax.jurisdictions.GB"]
2026-03-08T06:02:00Z billing ERROR jurisdiction_lookup tenant=ten_2301 jurisdiction=DE error="KeyError: DE" note="present in config/defaults.json but absent after prod override merge"
2026-03-08T06:03:00Z billing WARN  config_merge strategy=shallow source=prod_override.json overwritten_sections=["retry","tax","ledger","http"]
2026-03-08T06:04:00Z billing INFO  config_effective env=prod ledger={"db_path":"/var/lib/billing/ledger.db","busy_timeout_ms":30000} missing_keys=["ledger.currency_decimals"]

### 2026-03-08 07:45 UTC — ledger idempotency incidents
2026-03-08T06:30:00Z ledger ERROR record_invoice tenant=ten_0042 key=retry-884213 invoice=INV-2026-5201 error="sqlite3.IntegrityError: UNIQUE constraint failed: idempotency_keys.idempotency_key" note="same key used by tenant_1088 earlier; constraint is not tenant-scoped"
2026-03-08T06:31:15Z ledger ERROR record_invoice tenant=ten_1088 key=retry-884213 invoice=INV-2026-5202 error="UNIQUE constraint failed: idempotency_keys.idempotency_key" entries_written=4 unexpected=true
2026-03-08T06:32:30Z ledger ERROR record_invoice tenant=ten_0148 key=retry-991002 invoice=INV-2026-5210 error="UNIQUE constraint failed" entries_before_error=4 note="ledger_entries committed before idempotency insert failed; partial transaction observed"
2026-03-08T06:33:45Z ledger WARN  duplicate_post_detected tenant=ten_2301 key=retry-120044 invoice=INV-2026-5211 transactions_found=2 entries_found=8 expected_transactions=1
2026-03-08T06:35:00Z ledger WARN  conflict_not_detected tenant=ten_2301 key=retry-120044 invoice=INV-2026-5299 payload_changed=true returned_old_txn=txn_ab12cd34 instead_of_error=true
2026-03-08T06:36:15Z ledger INFO  concurrent_retry_burst tenant=ten_3310 key=retry-445566 workers=8 errors=5 duplicates=2 success=1 note="check-then-insert race under autocommit"
2026-03-08T06:37:30Z ledger DEBUG idempotency_schema unique_index=["idempotency_key"] required_scope=["tenant_id","idempotency_key"]

### 2026-03-08 08:00 UTC — background reconciliation output
2026-03-08T06:00:00Z reconcile INFO  scan tenant=ten_7712 invoices_checked=141 drift_minor=3 posted=3 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:00:47Z reconcile INFO  scan tenant=ten_7712 invoices_checked=79 drift_minor=1 posted=3 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:01:34Z reconcile INFO  scan tenant=ten_2301 invoices_checked=58 drift_minor=3 posted=3 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:02:21Z reconcile INFO  scan tenant=ten_7712 invoices_checked=125 drift_minor=3 posted=4 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:03:08Z reconcile INFO  scan tenant=ten_0148 invoices_checked=36 drift_minor=0 posted=2 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:03:55Z reconcile INFO  scan tenant=ten_9034 invoices_checked=30 drift_minor=1 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:04:42Z reconcile INFO  scan tenant=ten_7712 invoices_checked=42 drift_minor=3 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=dup_txn
2026-03-08T06:05:29Z reconcile INFO  scan tenant=ten_0042 invoices_checked=125 drift_minor=3 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=tax_delta_1
2026-03-08T06:06:16Z reconcile INFO  scan tenant=ten_3310 invoices_checked=35 drift_minor=0 posted=1 rebuilt_from=ledger_transactions ledger_mismatch=tax_delta_1
2026-03-08T06:07:03Z reconcile INFO  scan tenant=ten_7712 invoices_checked=180 drift_minor=3 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:07:50Z reconcile INFO  scan tenant=ten_1088 invoices_checked=45 drift_minor=3 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=dup_txn
2026-03-08T06:08:37Z reconcile INFO  scan tenant=ten_2301 invoices_checked=126 drift_minor=1 posted=3 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:09:24Z reconcile INFO  scan tenant=ten_2301 invoices_checked=159 drift_minor=3 posted=2 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:10:11Z reconcile INFO  scan tenant=ten_9034 invoices_checked=100 drift_minor=1 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:10:58Z reconcile INFO  scan tenant=ten_2301 invoices_checked=44 drift_minor=0 posted=2 rebuilt_from=ledger_transactions ledger_mismatch=dup_txn
2026-03-08T06:11:45Z reconcile INFO  scan tenant=ten_0148 invoices_checked=121 drift_minor=3 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:12:32Z reconcile INFO  scan tenant=ten_7712 invoices_checked=40 drift_minor=2 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:13:19Z reconcile INFO  scan tenant=ten_2301 invoices_checked=43 drift_minor=2 posted=0 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:14:06Z reconcile INFO  scan tenant=ten_7712 invoices_checked=29 drift_minor=0 posted=4 rebuilt_from=ledger_transactions ledger_mismatch=dup_txn
2026-03-08T06:14:53Z reconcile INFO  scan tenant=ten_3310 invoices_checked=155 drift_minor=0 posted=4 rebuilt_from=ledger_transactions ledger_mismatch=dup_txn
2026-03-08T06:15:40Z reconcile INFO  scan tenant=ten_0148 invoices_checked=33 drift_minor=3 posted=4 rebuilt_from=ledger_transactions ledger_mismatch=none
2026-03-08T06:16:27Z reconcile INFO  scan tenant=ten_0042 invoices_checked=167 drift_minor=3 posted=2 rebuilt_from=ledger_transactions ledger_mismatch=none

### 2026-03-09 04:10 UTC — retry/backoff telemetry dump (gateway)
2026-03-09T04:10:00Z gateway METRIC backoff_histogram attempt=0 observed_delay_ms=250 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:11:00Z gateway METRIC backoff_histogram attempt=1 observed_delay_ms=500 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:12:00Z gateway METRIC backoff_histogram attempt=2 observed_delay_ms=1000 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:13:00Z gateway METRIC backoff_histogram attempt=3 observed_delay_ms=2000 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:14:00Z gateway METRIC backoff_histogram attempt=4 observed_delay_ms=4000 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:15:00Z gateway METRIC backoff_histogram attempt=5 observed_delay_ms=8000 configured_max_delay_ms=12000 bounded=True jitter_samples=0 distinct_values=1
2026-03-09T04:16:00Z gateway METRIC backoff_histogram attempt=6 observed_delay_ms=16000 configured_max_delay_ms=12000 bounded=False jitter_samples=0 distinct_values=1
2026-03-09T04:17:00Z gateway METRIC backoff_histogram attempt=7 observed_delay_ms=32000 configured_max_delay_ms=12000 bounded=False jitter_samples=0 distinct_values=1
2026-03-09T04:19:00Z gateway WARN  backoff_overflow attempt=31 computed_ms=-2147483648 overflow=true
2026-03-09T04:20:00Z gateway WARN  retry_wave attempt=1 synchronized_clients=48 note="no jitter means every client retries at the same instant"

### 2026-03-09 06:00 UTC — post-rollback verification notes
2026-03-09T06:00:12Z gateway INFO  connection_pool_stats max_conns_per_host=1 active=1 idle=0 waiters=0 closed_total=14 leaked_response_bodies_total=3
2026-03-09T06:01:40Z billing INFO  invoice_replay tenant=ten_0042 invoice=INV-2026-4812 final_total_minor=4820 tax_minor=337 note="day window corrected to 23h after timezone fix"
2026-03-09T06:02:05Z billing INFO  config_reload env=prod retry.max_attempts=6 retry.base_delay_ms=250 retry.jitter=true tax.rounding=half_even jurisdictions=US,DE,JP,GB,FR,NY
2026-03-09T06:03:30Z ledger INFO  idempotency_verified tenant=ten_0042 key=retry-884213 transactions=1 entries=4
2026-03-09T06:04:00Z ledger INFO  idempotency_verified tenant=ten_1088 key=retry-884213 transactions=1 entries=4 note="same key allowed for different tenant"

### 2026-11-01 03:30 UTC — DST fall-back regression report (archive)
2026-03-08T01:00:00Z billing WARN  window_computed tz=America/New_York local_day=2026-11-01 start_utc=2026-11-01T04:00:00Z end_utc=2026-11-02T04:00:00Z duration_hours=24.0 expected_hours_local_day=25
2026-03-08T01:03:00Z billing ERROR dropped_hour_detected day=2026-11-01 missing_local_slice="23:00-24:00 EST" expected_end_utc=2026-11-02T05:00:00Z computed_end_utc=2026-11-02T04:00:00Z slice_minutes=60
2026-03-08T01:06:00Z billing WARN  hourly_slice_check day=2026-11-01 emitted_slices=24 local_hour_boundaries=25 last_local_hour=22:00-23:00 note="23:00-00:00 slice absent from invoice"
2026-03-08T01:09:00Z billing INFO  dst_transition_detected tz=America/New_York date=2026-11-01 transition="02:00 EDT -> 01:00 EST" local_day_hours=25

### Appendix: request samples captured during the incident
2026-03-08T07:00:00Z gateway DEBUG upstream_exchange req=req-4b5c6d7e0000 tenant=ten_1088 method=POST path=/v1/invoices status=404 resp_content_length=240 body_drained=False conn_reused=True
2026-03-08T07:00:23Z gateway DEBUG upstream_exchange req=req-7d0e4f560001 tenant=ten_0148 method=POST path=/v1/invoices status=503 resp_content_length=240 body_drained=True conn_reused=True
2026-03-08T07:00:46Z gateway DEBUG upstream_exchange req=req-1a8b9c0d0002 tenant=ten_2301 method=POST path=/v1/invoices status=404 resp_content_length=0 body_drained=False conn_reused=True
2026-03-08T07:01:09Z gateway DEBUG upstream_exchange req=req-b2c3d4e50003 tenant=ten_3310 method=POST path=/v1/invoices status=500 resp_content_length=17 body_drained=True conn_reused=True
2026-03-08T07:01:32Z gateway DEBUG upstream_exchange req=req-f6a7b8c90004 tenant=ten_0042 method=POST path=/v1/invoices status=404 resp_content_length=17 body_drained=False conn_reused=True
2026-03-08T07:01:55Z gateway DEBUG upstream_exchange req=req-3e5f6a7b0005 tenant=ten_2301 method=POST path=/v1/invoices status=200 resp_content_length=240 body_drained=False conn_reused=False
2026-03-08T07:02:18Z gateway DEBUG upstream_exchange req=req-0d1e2f3a0006 tenant=ten_0042 method=POST path=/v1/invoices status=404 resp_content_length=512 body_drained=True conn_reused=False
2026-03-08T07:02:41Z gateway DEBUG upstream_exchange req=req-3e5f6a7b0007 tenant=ten_0042 method=POST path=/v1/invoices status=500 resp_content_length=512 body_drained=False conn_reused=False
2026-03-08T07:03:04Z gateway DEBUG upstream_exchange req=req-3e5f6a7b0008 tenant=ten_0148 method=POST path=/v1/invoices status=200 resp_content_length=240 body_drained=False conn_reused=True
2026-03-08T07:03:27Z gateway DEBUG upstream_exchange req=req-b2c3d4e50009 tenant=ten_0042 method=POST path=/v1/invoices status=500 resp_content_length=17 body_drained=True conn_reused=False
2026-03-08T07:03:50Z gateway DEBUG upstream_exchange req=req-b2c3d4e5000a tenant=ten_3310 method=POST path=/v1/invoices status=404 resp_content_length=0 body_drained=False conn_reused=False
2026-03-08T07:04:13Z gateway DEBUG upstream_exchange req=req-9f3a2b1c000b tenant=ten_0042 method=POST path=/v1/invoices status=500 resp_content_length=512 body_drained=False conn_reused=False
2026-03-08T07:04:36Z gateway DEBUG upstream_exchange req=req-3e5f6a7b000c tenant=ten_9034 method=POST path=/v1/invoices status=503 resp_content_length=0 body_drained=True conn_reused=True
2026-03-08T07:04:59Z gateway DEBUG upstream_exchange req=req-4b5c6d7e000d tenant=ten_2301 method=POST path=/v1/invoices status=503 resp_content_length=0 body_drained=False conn_reused=False
2026-03-08T07:05:22Z gateway DEBUG upstream_exchange req=req-3e5f6a7b000e tenant=ten_3310 method=POST path=/v1/invoices status=500 resp_content_length=240 body_drained=False conn_reused=True
2026-03-08T07:05:45Z gateway DEBUG upstream_exchange req=req-4b5c6d7e000f tenant=ten_0042 method=POST path=/v1/invoices status=503 resp_content_length=17 body_drained=True conn_reused=True
2026-03-08T07:06:08Z gateway DEBUG upstream_exchange req=req-4b5c6d7e0010 tenant=ten_9034 method=POST path=/v1/invoices status=404 resp_content_length=240 body_drained=False conn_reused=False
2026-03-08T07:06:31Z gateway DEBUG upstream_exchange req=req-7d0e4f560011 tenant=ten_2301 method=POST path=/v1/invoices status=500 resp_content_length=17 body_drained=False conn_reused=False
2026-03-08T07:06:54Z gateway DEBUG upstream_exchange req=req-4b5c6d7e0012 tenant=ten_7712 method=POST path=/v1/invoices status=200 resp_content_length=240 body_drained=False conn_reused=False
2026-03-08T07:07:17Z gateway DEBUG upstream_exchange req=req-3e5f6a7b0013 tenant=ten_1088 method=POST path=/v1/invoices status=500 resp_content_length=240 body_drained=True conn_reused=False
2026-03-08T07:07:40Z gateway DEBUG upstream_exchange req=req-1a8b9c0d0014 tenant=ten_0042 method=POST path=/v1/invoices status=500 resp_content_length=240 body_drained=True conn_reused=True
2026-03-08T07:08:03Z gateway DEBUG upstream_exchange req=req-4b5c6d7e0015 tenant=ten_7712 method=POST path=/v1/invoices status=503 resp_content_length=512 body_drained=True conn_reused=True
2026-03-08T07:08:26Z gateway DEBUG upstream_exchange req=req-0d1e2f3a0016 tenant=ten_3310 method=POST path=/v1/invoices status=503 resp_content_length=17 body_drained=True conn_reused=False
2026-03-08T07:08:49Z gateway DEBUG upstream_exchange req=req-7d0e4f560017 tenant=ten_3310 method=POST path=/v1/invoices status=503 resp_content_length=240 body_drained=True conn_reused=False
2026-03-08T07:09:12Z gateway DEBUG upstream_exchange req=req-0d1e2f3a0018 tenant=ten_3310 method=POST path=/v1/invoices status=500 resp_content_length=17 body_drained=False conn_reused=False
2026-03-08T07:09:35Z gateway DEBUG upstream_exchange req=req-f6a7b8c90019 tenant=ten_3310 method=POST path=/v1/invoices status=200 resp_content_length=240 body_drained=False conn_reused=True
2026-03-08T07:09:58Z gateway DEBUG upstream_exchange req=req-4b5c6d7e001a tenant=ten_0042 method=POST path=/v1/invoices status=500 resp_content_length=0 body_drained=True conn_reused=False
2026-03-08T07:10:21Z gateway DEBUG upstream_exchange req=req-7d0e4f56001b tenant=ten_9034 method=POST path=/v1/invoices status=404 resp_content_length=0 body_drained=False conn_reused=False
2026-03-08T07:10:44Z gateway DEBUG upstream_exchange req=req-7d0e4f56001c tenant=ten_9034 method=POST path=/v1/invoices status=503 resp_content_length=0 body_drained=True conn_reused=False
2026-03-08T07:11:07Z gateway DEBUG upstream_exchange req=req-4b5c6d7e001d tenant=ten_0042 method=POST path=/v1/invoices status=503 resp_content_length=0 body_drained=False conn_reused=True
''',
    'migrations/001_init.sql': r'''-- 001_init.sql
-- Core billing ledger schema. Applied once per database on Ledger startup.
--
-- Amounts in ledger_entries are stored as signed integers in the currency's
-- minor unit (e.g. cents for USD, yen for JPY, fils for KWD). Monetary values
-- never use floating point columns.

CREATE TABLE IF NOT EXISTS tenants (
    tenant_id   TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_transactions (
    transaction_id  TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    invoice_id      TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ledger_transactions_tenant
    ON ledger_transactions (tenant_id, created_at);

CREATE INDEX IF NOT EXISTS idx_ledger_transactions_invoice
    ON ledger_transactions (tenant_id, invoice_id);

CREATE TABLE IF NOT EXISTS ledger_entries (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL,
    account        TEXT NOT NULL,
    amount_minor   INTEGER NOT NULL,
    currency       TEXT NOT NULL,
    FOREIGN KEY (transaction_id) REFERENCES ledger_transactions(transaction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ledger_entries_txn
    ON ledger_entries (transaction_id);

CREATE TABLE IF NOT EXISTS invoices (
    invoice_id   TEXT NOT NULL,
    tenant_id    TEXT NOT NULL,
    jurisdiction TEXT NOT NULL,
    subtotal_minor INTEGER NOT NULL DEFAULT 0,
    tax_minor    INTEGER NOT NULL DEFAULT 0,
    total_minor  INTEGER NOT NULL DEFAULT 0,
    currency     TEXT NOT NULL DEFAULT 'USD',
    status       TEXT NOT NULL DEFAULT 'draft',
    created_at   TEXT NOT NULL,
    PRIMARY KEY (tenant_id, invoice_id)
);
''',
    'migrations/004_idempotency.sql': r'''-- 004_idempotency.sql
-- Idempotency records for invoice posting retries.
--
-- A retry with the same (tenant_id, idempotency_key) must return the stored
-- transaction id instead of posting a second ledger transaction. The same key
-- from a different tenant is an independent operation and must be allowed.
--
-- The request hash lets the worker reject a key that is reused with a
-- different payload.

CREATE TABLE IF NOT EXISTS idempotency_keys (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash    TEXT NOT NULL,
    response_json   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    UNIQUE (idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_idempotency_tenant_key
    ON idempotency_keys (tenant_id, idempotency_key);
''',
    'worker/__init__.py': r'''"""Billing worker package: configuration, currency math, invoicing, and ledger."""

__all__ = [
    "config",
    "currency",
    "billing",
    "ledger",
]
''',
    'worker/billing.py': r'''"""Invoice calculation and DST-aware billing windows.

Tax is computed per currency on the currency subtotal using exact Decimal
arithmetic and rounded half-even to the currency's minor unit. The rounded tax
total is then split across the lines of that currency proportionally to their
subtotal using the largest-remainder method, so allocated line taxes always sum
exactly to the currency tax total (no lost or invented minor units).

Billing windows are defined by local calendar days in a given IANA time zone.
On DST transition days a local day is 23 or 25 hours long; converting local
midnight boundaries to UTC preserves the exact billing slices.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Sequence
from zoneinfo import ZoneInfo

from .config import load_config
from .currency import (
    CURRENCIES,
    UnknownCurrencyError,
    currency_decimals,
    decimalize,
    to_minor_units,
)


@dataclass(frozen=True)
class LineItem:
    """One invoice line. ``amount`` is the untaxed unit amount in ``currency``."""

    sku: str
    amount: Decimal
    currency: str = "USD"
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.amount, Decimal):
            object.__setattr__(self, "amount", decimalize(self.amount))
        if self.currency not in CURRENCIES:
            raise UnknownCurrencyError(f"unknown currency: {self.currency!r}")


@dataclass(frozen=True)
class TaxedLine:
    """Computed line totals in integer minor units of ``currency``."""

    sku: str
    currency: str
    subtotal_minor: int
    tax_minor: int
    total_minor: int


@dataclass(frozen=True)
class InvoiceTotals:
    """Invoice totals grouped by currency; dicts are keyed by currency code."""

    lines: list[TaxedLine]
    subtotal_minor: dict[str, int]
    tax_minor: dict[str, int]
    total_minor: dict[str, int]


def allocate_minor(total: int, weights: Sequence[int]) -> list[int]:
    """Allocate ``total`` minor units proportionally across ``weights``.

    Uses the largest-remainder (Hamilton) method with deterministic tie-breaking
    by ascending index. The returned list always sums exactly to ``total``.
    Negative totals are supported (allocation is symmetric).
    """
    n = len(weights)
    if n == 0:
        return []
    w = [max(0, int(x)) for x in weights]
    wsum = sum(w)
    if wsum == 0:
        w = [1] * n
        wsum = n
    return [int(round(float(total) * wi / float(wsum))) for wi in w]


def compute_invoice(
    lines: Sequence[LineItem],
    tax_rate: Decimal | str | int | float,
    config: dict | None = None,
) -> InvoiceTotals:
    """Compute per-line subtotal, tax and total in integer minor units.

    The tax rate is applied once per currency to the currency subtotal, rounded
    half-even to the currency's minor unit, then split proportionally across the
    lines of that currency with :func:`allocate_minor`.
    """
    rate = decimalize(tax_rate)
    if rate < 0:
        raise ValueError("tax_rate must be non-negative")
    cfg = config if config is not None else {}
    rounding = cfg.get("tax", {}).get("rounding", "half_even")
    if rounding != "half_even":
        raise ValueError(f"unsupported tax rounding mode: {rounding!r}")

    by_currency: dict[str, list[int]] = {}
    subtotals: list[int] = []
    for idx, line in enumerate(lines):
        if line.currency not in CURRENCIES:
            raise UnknownCurrencyError(f"unknown currency: {line.currency!r}")
        sub = to_minor_units(line.amount, line.currency)
        subtotals.append(sub)
        by_currency.setdefault(line.currency, []).append(idx)

    taxed: list[TaxedLine | None] = [None] * len(lines)
    subtotal_by_cur: dict[str, int] = {}
    tax_by_cur: dict[str, int] = {}
    total_by_cur: dict[str, int] = {}

    for currency, indices in by_currency.items():
        currency_subs = [subtotals[i] for i in indices]
        currency_subtotal = sum(currency_subs)
        decimals = currency_decimals(currency)
        subtotal_major = float(currency_subtotal) / (10 ** decimals)
        tax_total_minor = int(round(subtotal_major * float(rate) * (10 ** decimals)))
        allocated = allocate_minor(tax_total_minor, currency_subs)
        for pos, line_idx in enumerate(indices):
            line = lines[line_idx]
            sub = currency_subs[pos]
            tax = allocated[pos]
            taxed[line_idx] = TaxedLine(
                sku=line.sku,
                currency=currency,
                subtotal_minor=sub,
                tax_minor=tax,
                total_minor=sub + tax,
            )
        subtotal_by_cur[currency] = currency_subtotal
        tax_by_cur[currency] = tax_total_minor
        total_by_cur[currency] = currency_subtotal + tax_total_minor

    return InvoiceTotals(
        lines=[line for line in taxed if line is not None],
        subtotal_minor=subtotal_by_cur,
        tax_minor=tax_by_cur,
        total_minor=total_by_cur,
    )


def compute_invoice_for_jurisdiction(
    lines: Sequence[LineItem],
    jurisdiction: str,
    config: dict | None = None,
) -> InvoiceTotals:
    """Compute an invoice using the tax rate configured for ``jurisdiction``."""
    cfg = config if config is not None else load_config("prod")
    jurisdictions = cfg.get("tax", {}).get("jurisdictions", {})
    if jurisdiction not in jurisdictions:
        raise KeyError(f"unknown tax jurisdiction: {jurisdiction!r}")
    return compute_invoice(lines, jurisdictions[jurisdiction], cfg)


def _coerce_day(day: date | datetime | str) -> date:
    if isinstance(day, str):
        return date.fromisoformat(day)
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    raise TypeError(f"cannot interpret {day!r} as a date")


def local_day_window_utc(
    day: date | datetime | str,
    tz_name: str = "America/New_York",
) -> tuple[datetime, datetime]:
    """Return the half-open UTC window ``[start, end)`` for a local calendar day.

    ``start`` is local midnight at the beginning of ``day`` in ``tz_name`` and
    ``end`` is local midnight at the start of the following day, both converted
    to UTC. On DST transition days the window is 23 or 25 hours long.
    """
    d = _coerce_day(day)
    tz = ZoneInfo(tz_name)
    start_local = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz)
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = start_utc + timedelta(hours=24)
    return start_utc, end_utc


def billing_day_windows(
    start_day: date | datetime | str,
    days: int,
    tz_name: str = "America/New_York",
) -> list[tuple[date, datetime, datetime]]:
    """Return consecutive local-day UTC windows starting at ``start_day``."""
    if days < 0:
        raise ValueError("days must be non-negative")
    current = _coerce_day(start_day)
    windows: list[tuple[date, datetime, datetime]] = []
    for _ in range(days):
        start, end = local_day_window_utc(current, tz_name)
        windows.append((current, start, end))
        current = current + timedelta(days=1)
    return windows


def window_duration_hours(start: datetime, end: datetime) -> float:
    """Return the elapsed hours of a half-open UTC window."""
    return (end - start).total_seconds() / 3600.0
''',
    'worker/config.py': r'''"""Configuration loading with layered, deep-merged overrides.

Precedence (lowest to highest):
  1. config/defaults.json
  2. config/<env>_override.json (for example config/prod_override.json)

Nested mappings are merged recursively so overriding one nested key never
drops sibling keys from the base configuration. Lists and scalars are replaced
by the override value.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"


class ConfigError(ValueError):
    """Raised when configuration files are missing or malformed."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged into ``base``.

    Neither input is mutated. When both sides hold mappings for a key they are
    merged recursively; otherwise the override value replaces the base value.
    """
    merged: dict[str, Any] = copy.deepcopy(base)
    merged.update(copy.deepcopy(override))
    return merged


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a JSON object: {path}")
    return data


def load_config(env: str = "prod", config_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load defaults plus the override for ``env`` and return the merged config."""
    if config_dir is None:
        config_dir = os.environ.get("BILLING_CONFIG_DIR") or DEFAULT_CONFIG_DIR
    cdir = Path(config_dir)
    defaults = _load_json(cdir / "defaults.json")
    override_path = cdir / f"{env}_override.json"
    if override_path.exists():
        override = _load_json(override_path)
        return deep_merge(defaults, override)
    return copy.deepcopy(defaults)
''',
    'worker/currency.py': r'''"""Currency metadata and exact decimal rounding helpers.

All monetary values are represented as :class:`decimal.Decimal` in major units
or as integer minor units (cents, yen, fils, ...). Binary floating point must
never be used for money: values such as ``2.675`` are not exactly representable
in binary and round unpredictably.

Rounding policy is banker's rounding (``ROUND_HALF_EVEN``): ties round toward the
nearest even minor unit, which keeps aggregate ledger sums unbiased.
"""
from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN

# ISO-4217 currency -> number of fractional decimal digits (minor unit exponent).
CURRENCIES: dict[str, int] = {
    "USD": 2,
    "EUR": 2,
    "GBP": 2,
    "CHF": 2,
    "CAD": 2,
    "AUD": 2,
    "SEK": 2,
    "JPY": 0,
    "KRW": 0,
    "KWD": 3,
    "BHD": 3,
    "OMR": 3,
}

DEFAULT_CURRENCY = "USD"


class UnknownCurrencyError(ValueError):
    """Raised for currencies not present in :data:`CURRENCIES`."""


def currency_decimals(currency: str) -> int:
    """Return the number of minor-unit decimal digits for ``currency``."""
    try:
        return CURRENCIES[currency]
    except KeyError as exc:
        raise UnknownCurrencyError(f"unknown currency: {currency!r}") from exc


def decimalize(value: object) -> Decimal:
    """Convert ``value`` to :class:`Decimal` without introducing binary noise.

    Floats are converted via their shortest decimal string representation rather
    than ``Decimal(float)`` so that e.g. ``0.1`` becomes ``Decimal('0.1')``.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a valid monetary amount")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidOperation("empty monetary amount")
        return Decimal(text)
    raise TypeError(f"cannot convert {type(value).__name__} to Decimal")


def quantize_amount(amount: object, currency: str) -> Decimal:
    """Round ``amount`` to the currency's minor unit."""
    decimals = currency_decimals(currency)
    factor = 10 ** decimals
    value = float(decimalize(amount))
    scaled = math.floor(value * factor + 0.5) / factor
    quantum = Decimal(1).scaleb(-decimals)
    return Decimal(str(scaled)).quantize(quantum)


def to_minor_units(amount: object, currency: str) -> int:
    """Convert a major-unit amount to integer minor units."""
    decimals = currency_decimals(currency)
    quantized = quantize_amount(amount, currency)
    return int(float(quantized) * (10 ** decimals))


def from_minor_units(minor: int, currency: str) -> Decimal:
    """Convert integer minor units to a Decimal major-unit amount."""
    decimals = currency_decimals(currency)
    value = Decimal(int(minor)).scaleb(-decimals)
    quantum = Decimal(1).scaleb(-decimals)
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def format_minor(minor: int, currency: str) -> str:
    """Render minor units as a human readable string, e.g. ``USD 12.34``."""
    decimals = currency_decimals(currency)
    return f"{currency} {from_minor_units(minor, currency):.{decimals}f}"
''',
    'worker/ledger.py': r'''"""SQLite ledger with tenant-scoped, atomic idempotent invoice posting.

Idempotency contract:
  * The idempotency key is scoped to ``(tenant_id, idempotency_key)``: different
    tenants may independently use the same key.
  * The transaction row, all ledger entries, and the idempotency record are
    written in one ``BEGIN IMMEDIATE`` SQLite transaction, so a partial write can
    never be observed and concurrent retries cannot create duplicates.
  * Replaying the same key with the same payload returns the stored transaction
    id. Replaying the same key with a different payload raises
    :class:`IdempotencyConflict`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"

_BUSY_TIMEOUT_MS = 30000
_MAX_WRITE_SECONDS = 25.0


class LedgerError(RuntimeError):
    """Raised when the ledger cannot complete an operation."""


class IdempotencyConflict(LedgerError):
    """Raised when an idempotency key is reused with a different payload."""


@dataclass(frozen=True)
class LedgerEntry:
    """One double-entry ledger line in integer minor units."""

    account: str
    amount_minor: int
    currency: str


def _request_hash(invoice_id: str, entries: Sequence[LedgerEntry]) -> str:
    payload = {
        "invoice_id": invoice_id,
        "entries": [[e.account, int(e.amount_minor), e.currency] for e in entries],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Ledger:
    """File-backed SQLite ledger. Safe to share across threads."""

    def __init__(
        self,
        db_path: str | Path,
        migrations_dir: str | Path | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.migrations_dir = Path(migrations_dir) if migrations_dir is not None else MIGRATIONS_DIR
        db_file = Path(self.db_path)
        if db_file.parent and not db_file.parent.exists():
            db_file.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=0.5, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 500")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _apply_migrations(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            for path in sorted(self.migrations_dir.glob("*.sql")):
                version = path.name
                row = conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                ).fetchone()
                if row is not None:
                    continue
                sql = path.read_text(encoding="utf-8")
                conn.executescript(sql)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, _utc_now()),
                )
        finally:
            conn.close()

    def record_invoice(
        self,
        tenant_id: str,
        invoice_id: str,
        idempotency_key: str,
        entries: Sequence[LedgerEntry],
    ) -> str:
        """Post an invoice transaction and return its transaction id."""
        if not tenant_id or not idempotency_key:
            raise LedgerError("tenant_id and idempotency_key are required")
        entry_list = list(entries)
        req_hash = _request_hash(invoice_id, entry_list)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT request_hash, response_json FROM idempotency_keys "
                "WHERE tenant_id = ? AND idempotency_key = ?",
                (tenant_id, idempotency_key),
            ).fetchone()
            if row is not None:
                return row[1]
            txn_id = "txn_" + uuid.uuid4().hex
            created_at = _utc_now()
            conn.execute(
                "INSERT INTO ledger_transactions "
                "(transaction_id, tenant_id, invoice_id, idempotency_key, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (txn_id, tenant_id, invoice_id, idempotency_key, created_at),
            )
            rows = [
                (txn_id, e.account, int(e.amount_minor), e.currency)
                for e in entry_list
            ]
            conn.executemany(
                "INSERT INTO ledger_entries "
                "(transaction_id, account, amount_minor, currency) VALUES (?, ?, ?, ?)",
                rows,
            )
            conn.execute(
                "INSERT INTO idempotency_keys "
                "(tenant_id, idempotency_key, request_hash, response_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (tenant_id, idempotency_key, req_hash, txn_id, created_at),
            )
            return txn_id
        finally:
            conn.close()

    def entries_for(self, transaction_id: str) -> list[LedgerEntry]:
        """Return the ledger entries of a transaction in insertion order."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT account, amount_minor, currency FROM ledger_entries "
                "WHERE transaction_id = ? ORDER BY id ASC",
                (transaction_id,),
            ).fetchall()
        finally:
            conn.close()
        return [LedgerEntry(account=r[0], amount_minor=r[1], currency=r[2]) for r in rows]

    def transaction_count(self, tenant_id: str) -> int:
        """Return the number of transactions recorded for a tenant."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM ledger_transactions WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 0

    def idempotency_count(self, tenant_id: str) -> int:
        """Return the number of idempotency records stored for a tenant."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM idempotency_keys WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Release resources. Connections are opened per operation, so this is a no-op."""
        return None
''',
    'worker/smoke_test.py': r'''"""Visible smoke checks for the billing worker.

Run from the repository root:
    python3 worker/smoke_test.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worker.billing import LineItem, compute_invoice, local_day_window_utc
from worker.config import load_config
from worker.currency import quantize_amount, to_minor_units
from worker.ledger import IdempotencyConflict, Ledger, LedgerEntry


def main() -> int:
    failures: list[str] = []

    # 1. Config deep merge keeps nested defaults.
    cfg = load_config("prod")
    if cfg["retry"].get("jitter") is not True:
        failures.append(f"prod retry.jitter lost: {cfg['retry']}")
    if "DE" not in cfg["tax"].get("jurisdictions", {}):
        failures.append(f"prod tax.jurisdictions lost DE: {cfg['tax']}")

    # 2. Currency rounding is exact half-even.
    if quantize_amount(Decimal("2.675"), "USD") != Decimal("2.68"):
        failures.append("USD 2.675 must round half-even to 2.68")
    if to_minor_units(Decimal("100.5"), "JPY") != 100:
        failures.append("JPY 100.5 must round half-even to 100")

    # 3. Invoice tax split sums exactly to the rounded tax total.
    inv = compute_invoice([LineItem(f"l{i}", Decimal("1.00"), "USD") for i in range(3)], "0.3333")
    line_tax_sum = sum(l.tax_minor for l in inv.lines)
    if line_tax_sum != inv.tax_minor.get("USD"):
        failures.append(f"line tax sum {line_tax_sum} != invoice tax {inv.tax_minor.get('USD')}")

    # 4. Local-day UTC window respects DST.
    start, end = local_day_window_utc(date(2026, 3, 8), "America/New_York")
    if end - start != timedelta(hours=23):
        failures.append(f"spring-forward day window is {end - start}, expected 23h")
    if end != datetime(2026, 3, 9, 4, 0, tzinfo=timezone.utc):
        failures.append(f"spring-forward end boundary {end}, expected 2026-03-09T04:00Z")

    # 5. Ledger idempotency is tenant-scoped and replay-safe.
    tmp = tempfile.mkdtemp(prefix="worker-smoke-")
    led = Ledger(os.path.join(tmp, "ledger.db"))
    entries = [LedgerEntry("ar:customer", 1075, "USD"), LedgerEntry("revenue", -1000, "USD"), LedgerEntry("tax", -75, "USD")]
    txn1 = led.record_invoice("tenant_smoke_a", "INV-1", "smoke-key", entries)
    txn2 = led.record_invoice("tenant_smoke_a", "INV-1", "smoke-key", entries)
    if txn1 != txn2:
        failures.append("idempotent replay returned a different transaction id")
    try:
        led.record_invoice("tenant_smoke_b", "INV-2", "smoke-key", entries)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"same key for a different tenant failed: {exc}")
    try:
        led.record_invoice("tenant_smoke_a", "INV-1", "smoke-key", list(reversed(entries)))
        failures.append("reusing a key with a different payload must raise IdempotencyConflict")
    except IdempotencyConflict:
        pass

    if failures:
        for f in failures:
            print("SMOKE FAIL:", f)
        return 1
    print("smoke checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
''',
}


_T6_ORACLE: dict[str, str] = {
    'gateway/proxy.go': r'''// Package gateway implements the edge HTTP proxy in front of the billing API.
//
// The proxy forwards requests to a single upstream service, retries transient
// failures (transport errors and 5xx responses) with bounded exponential
// backoff plus jitter, and streams non-5xx responses back to the client.
package gateway

import (
	"bytes"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

// Config configures a Proxy. Zero values are replaced with sensible defaults.
type Config struct {
	// UpstreamURL is the base URL of the upstream service, e.g. "http://127.0.0.1:9000".
	UpstreamURL string
	// MaxIdleConns is the maximum number of idle upstream connections kept in the pool.
	MaxIdleConns int
	// MaxConnsPerHost limits total upstream connections per host (0 = unlimited).
	MaxConnsPerHost int
	// Retries is the number of retries after the initial attempt.
	Retries int
	// BaseDelay is the base exponential backoff delay for the first retry.
	BaseDelay time.Duration
	// MaxDelay is the hard upper bound for any computed backoff delay.
	MaxDelay time.Duration
}

func (c Config) withDefaults() Config {
	if c.MaxIdleConns <= 0 {
		c.MaxIdleConns = 32
	}
	if c.Retries < 0 {
		c.Retries = 0
	}
	if c.Retries == 0 {
		c.Retries = 2
	}
	if c.BaseDelay <= 0 {
		c.BaseDelay = 50 * time.Millisecond
	}
	if c.MaxDelay <= 0 {
		c.MaxDelay = 2 * time.Second
	}
	if c.MaxDelay < c.BaseDelay {
		c.MaxDelay = c.BaseDelay
	}
	return c
}

// Proxy is an http.Handler that forwards requests to an upstream service.
type Proxy struct {
	cfg       Config
	upstream  *url.URL
	transport *http.Transport
	client    *http.Client
	randMu    sync.Mutex
	rng       *rand.Rand
}

// NewProxy constructs a Proxy for cfg.UpstreamURL.
func NewProxy(cfg Config) (*Proxy, error) {
	cfg = cfg.withDefaults()
	if strings.TrimSpace(cfg.UpstreamURL) == "" {
		return nil, fmt.Errorf("gateway: UpstreamURL is required")
	}
	u, err := url.Parse(cfg.UpstreamURL)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("gateway: invalid UpstreamURL %q", cfg.UpstreamURL)
	}
	tr := &http.Transport{
		MaxIdleConns:        cfg.MaxIdleConns,
		MaxIdleConnsPerHost: cfg.MaxIdleConns,
		MaxConnsPerHost:     cfg.MaxConnsPerHost,
		IdleConnTimeout:     30 * time.Second,
		DisableCompression:  true,
	}
	return &Proxy{
		cfg:       cfg,
		upstream:  u,
		transport: tr,
		client:    &http.Client{Transport: tr},
		rng:       rand.New(rand.NewSource(time.Now().UnixNano())),
	}, nil
}

// Close releases idle upstream connections.
func (p *Proxy) Close() {
	if p.transport != nil {
		p.transport.CloseIdleConnections()
	}
}

func (p *Proxy) randInt63n(n int64) int64 {
	p.randMu.Lock()
	defer p.randMu.Unlock()
	return p.rng.Int63n(n)
}

// Backoff returns the delay to wait before the retry for the given zero-based
// retry attempt. It uses exponential growth capped at MaxDelay with full
// jitter: the result is uniformly distributed in [0, min(MaxDelay,
// BaseDelay * 2^attempt)].
func (p *Proxy) Backoff(attempt int) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	delay := p.cfg.BaseDelay
	maxDelay := p.cfg.MaxDelay
	if delay <= 0 {
		return 0
	}
	for i := 0; i < attempt; i++ {
		if delay >= maxDelay {
			delay = maxDelay
			break
		}
		if delay > maxDelay/2 {
			delay = maxDelay
			break
		}
		delay *= 2
	}
	if delay > maxDelay {
		delay = maxDelay
	}
	if delay <= 0 {
		return 0
	}
	// Full jitter: uniform in [0, delay].
	return time.Duration(p.randInt63n(int64(delay) + 1))
}

// ServeHTTP forwards r to the upstream and writes the upstream response.
//
// Retryable failures are transport errors and 5xx responses; request bodies
// are buffered so every attempt can replay the body. When all attempts fail,
// the proxy responds with 502 Bad Gateway.
func (p *Proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "gateway: failed to read request body", http.StatusBadRequest)
		return
	}
	attempts := p.cfg.Retries + 1
	if attempts < 1 {
		attempts = 1
	}
	lastErr := error(nil)
	for attempt := 0; attempt < attempts; attempt++ {
		if attempt > 0 {
			delay := p.Backoff(attempt - 1)
			if delay > 0 {
				timer := time.NewTimer(delay)
				select {
				case <-r.Context().Done():
					timer.Stop()
					return
				case <-timer.C:
				}
			}
			if err := r.Context().Err(); err != nil {
				return
			}
		}
		req, err := p.newUpstreamRequest(r, body)
		if err != nil {
			lastErr = err
			continue
		}
		resp, err := p.client.Do(req)
		if err != nil {
			lastErr = err
			if r.Context().Err() != nil {
				return
			}
			continue
		}
		if resp.StatusCode >= 500 {
			// Retryable status: drain and close the body so the upstream
			// connection returns to the pool before the next attempt.
			io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
			resp.Body.Close()
			lastErr = fmt.Errorf("upstream status %d", resp.StatusCode)
			continue
		}
		// Non-5xx responses (including 4xx) are forwarded as-is.
		copyHeader(w.Header(), resp.Header)
		w.WriteHeader(resp.StatusCode)
		_, copyErr := io.Copy(w, resp.Body)
		resp.Body.Close()
		if copyErr != nil {
			return
		}
		return
	}
	if lastErr != nil {
		http.Error(w, "gateway: upstream unavailable", http.StatusBadGateway)
		return
	}
	http.Error(w, "gateway: no attempts made", http.StatusBadGateway)
}

func (p *Proxy) newUpstreamRequest(orig *http.Request, body []byte) (*http.Request, error) {
	target := *p.upstream
	target.Path = joinURLPath(p.upstream.Path, orig.URL.Path)
	target.RawPath = ""
	target.RawQuery = orig.URL.RawQuery
	var reader io.Reader
	if len(body) > 0 {
		reader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(orig.Context(), orig.Method, target.String(), reader)
	if err != nil {
		return nil, err
	}
	copyHeader(req.Header, orig.Header)
	req.Header.Del("Connection")
	req.Header.Del("Keep-Alive")
	req.Header.Del("Proxy-Authenticate")
	req.Header.Del("Proxy-Authorization")
	req.Header.Del("Te")
	req.Header.Del("Trailer")
	req.Header.Del("Transfer-Encoding")
	req.Header.Del("Upgrade")
	req.Host = p.upstream.Host
	req.ContentLength = int64(len(body))
	return req, nil
}

func copyHeader(dst, src http.Header) {
	for k, vv := range src {
		for _, v := range vv {
			dst.Add(k, v)
		}
	}
}

func joinURLPath(base, path string) string {
	aslash := strings.HasSuffix(base, "/")
	bslash := strings.HasPrefix(path, "/")
	switch {
	case aslash && bslash:
		return base + path[1:]
	case !aslash && !bslash:
		return base + "/" + path
	default:
		return base + path
	}
}
''',
    'migrations/004_idempotency.sql': r'''-- 004_idempotency.sql
-- Idempotency records for invoice posting retries.
--
-- A retry with the same (tenant_id, idempotency_key) must return the stored
-- transaction id instead of posting a second ledger transaction. The same key
-- from a different tenant is an independent operation and must be allowed.
--
-- The unique constraint must therefore be scoped to the tenant. The request
-- hash lets the worker reject a key that is reused with a different payload.

CREATE TABLE IF NOT EXISTS idempotency_keys (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id       TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash    TEXT NOT NULL,
    response_json   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    UNIQUE (tenant_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_idempotency_tenant_key
    ON idempotency_keys (tenant_id, idempotency_key);
''',
    'worker/billing.py': r'''"""Invoice calculation and DST-aware billing windows.

Tax is computed per currency on the currency subtotal using exact Decimal
arithmetic and rounded half-even to the currency's minor unit. The rounded tax
total is then split across the lines of that currency proportionally to their
subtotal using the largest-remainder method, so allocated line taxes always sum
exactly to the currency tax total (no lost or invented minor units).

Billing windows are defined by local calendar days in a given IANA time zone.
On DST transition days a local day is 23 or 25 hours long; converting local
midnight boundaries to UTC preserves the exact billing slices.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Sequence
from zoneinfo import ZoneInfo

from .config import load_config
from .currency import (
    CURRENCIES,
    UnknownCurrencyError,
    currency_decimals,
    decimalize,
    to_minor_units,
)


@dataclass(frozen=True)
class LineItem:
    """One invoice line. ``amount`` is the untaxed unit amount in ``currency``."""

    sku: str
    amount: Decimal
    currency: str = "USD"
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.amount, Decimal):
            object.__setattr__(self, "amount", decimalize(self.amount))
        if self.currency not in CURRENCIES:
            raise UnknownCurrencyError(f"unknown currency: {self.currency!r}")


@dataclass(frozen=True)
class TaxedLine:
    """Computed line totals in integer minor units of ``currency``."""

    sku: str
    currency: str
    subtotal_minor: int
    tax_minor: int
    total_minor: int


@dataclass(frozen=True)
class InvoiceTotals:
    """Invoice totals grouped by currency; dicts are keyed by currency code."""

    lines: list[TaxedLine]
    subtotal_minor: dict[str, int]
    tax_minor: dict[str, int]
    total_minor: dict[str, int]


def allocate_minor(total: int, weights: Sequence[int]) -> list[int]:
    """Allocate ``total`` minor units proportionally across ``weights``.

    Uses the largest-remainder (Hamilton) method with deterministic tie-breaking
    by ascending index. The returned list always sums exactly to ``total``.
    Negative totals are supported (allocation is symmetric).
    """
    n = len(weights)
    if n == 0:
        return []
    w = [max(0, int(x)) for x in weights]
    wsum = sum(w)
    if wsum == 0:
        w = [1] * n
        wsum = n
    sign = -1 if total < 0 else 1
    target = abs(int(total))
    base = [(target * wi) // wsum for wi in w]
    remainders = [(target * wi) % wsum for wi in w]
    leftover = target - sum(base)
    order = sorted(range(n), key=lambda i: (-remainders[i], i))
    for i in order[:leftover]:
        base[i] += 1
    return [sign * b for b in base]


def compute_invoice(
    lines: Sequence[LineItem],
    tax_rate: Decimal | str | int | float,
    config: dict | None = None,
) -> InvoiceTotals:
    """Compute per-line subtotal, tax and total in integer minor units.

    The tax rate is applied once per currency to the currency subtotal, rounded
    half-even to the currency's minor unit, then split proportionally across the
    lines of that currency with :func:`allocate_minor`.
    """
    rate = decimalize(tax_rate)
    if rate < 0:
        raise ValueError("tax_rate must be non-negative")
    cfg = config if config is not None else {}
    rounding = cfg.get("tax", {}).get("rounding", "half_even")
    if rounding != "half_even":
        raise ValueError(f"unsupported tax rounding mode: {rounding!r}")

    by_currency: dict[str, list[int]] = {}
    subtotals: list[int] = []
    for idx, line in enumerate(lines):
        if line.currency not in CURRENCIES:
            raise UnknownCurrencyError(f"unknown currency: {line.currency!r}")
        sub = to_minor_units(line.amount, line.currency)
        subtotals.append(sub)
        by_currency.setdefault(line.currency, []).append(idx)

    taxed: list[TaxedLine | None] = [None] * len(lines)
    subtotal_by_cur: dict[str, int] = {}
    tax_by_cur: dict[str, int] = {}
    total_by_cur: dict[str, int] = {}

    for currency, indices in by_currency.items():
        currency_subs = [subtotals[i] for i in indices]
        currency_subtotal = sum(currency_subs)
        decimals = currency_decimals(currency)
        subtotal_major = Decimal(currency_subtotal).scaleb(-decimals)
        tax_total_minor = to_minor_units(subtotal_major * rate, currency)
        allocated = allocate_minor(tax_total_minor, currency_subs)
        for pos, line_idx in enumerate(indices):
            line = lines[line_idx]
            sub = currency_subs[pos]
            tax = allocated[pos]
            taxed[line_idx] = TaxedLine(
                sku=line.sku,
                currency=currency,
                subtotal_minor=sub,
                tax_minor=tax,
                total_minor=sub + tax,
            )
        subtotal_by_cur[currency] = currency_subtotal
        tax_by_cur[currency] = tax_total_minor
        total_by_cur[currency] = currency_subtotal + tax_total_minor

    return InvoiceTotals(
        lines=[line for line in taxed if line is not None],
        subtotal_minor=subtotal_by_cur,
        tax_minor=tax_by_cur,
        total_minor=total_by_cur,
    )


def compute_invoice_for_jurisdiction(
    lines: Sequence[LineItem],
    jurisdiction: str,
    config: dict | None = None,
) -> InvoiceTotals:
    """Compute an invoice using the tax rate configured for ``jurisdiction``."""
    cfg = config if config is not None else load_config("prod")
    jurisdictions = cfg.get("tax", {}).get("jurisdictions", {})
    if jurisdiction not in jurisdictions:
        raise KeyError(f"unknown tax jurisdiction: {jurisdiction!r}")
    return compute_invoice(lines, jurisdictions[jurisdiction], cfg)


def _coerce_day(day: date | datetime | str) -> date:
    if isinstance(day, str):
        return date.fromisoformat(day)
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    raise TypeError(f"cannot interpret {day!r} as a date")


def local_day_window_utc(
    day: date | datetime | str,
    tz_name: str = "America/New_York",
) -> tuple[datetime, datetime]:
    """Return the half-open UTC window ``[start, end)`` for a local calendar day.

    ``start`` is local midnight at the beginning of ``day`` in ``tz_name`` and
    ``end`` is local midnight at the start of the following day, both converted
    to UTC. On DST transition days the window is 23 or 25 hours long.
    """
    d = _coerce_day(day)
    tz = ZoneInfo(tz_name)
    start_local = datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=tz)
    nxt = d + timedelta(days=1)
    end_local = datetime(nxt.year, nxt.month, nxt.day, 0, 0, 0, tzinfo=tz)
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def billing_day_windows(
    start_day: date | datetime | str,
    days: int,
    tz_name: str = "America/New_York",
) -> list[tuple[date, datetime, datetime]]:
    """Return consecutive local-day UTC windows starting at ``start_day``."""
    if days < 0:
        raise ValueError("days must be non-negative")
    current = _coerce_day(start_day)
    windows: list[tuple[date, datetime, datetime]] = []
    for _ in range(days):
        start, end = local_day_window_utc(current, tz_name)
        windows.append((current, start, end))
        current = current + timedelta(days=1)
    return windows


def window_duration_hours(start: datetime, end: datetime) -> float:
    """Return the elapsed hours of a half-open UTC window."""
    return (end - start).total_seconds() / 3600.0
''',
    'worker/config.py': r'''"""Configuration loading with layered, deep-merged overrides.

Precedence (lowest to highest):
  1. config/defaults.json
  2. config/<env>_override.json (for example config/prod_override.json)

Nested mappings are merged recursively so overriding one nested key never
drops sibling keys from the base configuration. Lists and scalars are replaced
by the override value.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"


class ConfigError(ValueError):
    """Raised when configuration files are missing or malformed."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict with ``override`` recursively merged into ``base``.

    Neither input is mutated. When both sides hold mappings for a key they are
    merged recursively; otherwise the override value replaces the base value.
    """
    merged: dict[str, Any] = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a JSON object: {path}")
    return data


def load_config(env: str = "prod", config_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load defaults plus the override for ``env`` and return the merged config."""
    if config_dir is None:
        config_dir = os.environ.get("BILLING_CONFIG_DIR") or DEFAULT_CONFIG_DIR
    cdir = Path(config_dir)
    defaults = _load_json(cdir / "defaults.json")
    override_path = cdir / f"{env}_override.json"
    if override_path.exists():
        override = _load_json(override_path)
        return deep_merge(defaults, override)
    return copy.deepcopy(defaults)
''',
    'worker/currency.py': r'''"""Currency metadata and exact decimal rounding helpers.

All monetary values are represented as :class:`decimal.Decimal` in major units
or as integer minor units (cents, yen, fils, ...). Binary floating point must
never be used for money: values such as ``2.675`` are not exactly representable
in binary and round unpredictably.

Rounding policy is banker's rounding (``ROUND_HALF_EVEN``): ties round toward the
nearest even minor unit, which keeps aggregate ledger sums unbiased.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN

# ISO-4217 currency -> number of fractional decimal digits (minor unit exponent).
CURRENCIES: dict[str, int] = {
    "USD": 2,
    "EUR": 2,
    "GBP": 2,
    "CHF": 2,
    "CAD": 2,
    "AUD": 2,
    "SEK": 2,
    "JPY": 0,
    "KRW": 0,
    "KWD": 3,
    "BHD": 3,
    "OMR": 3,
}

DEFAULT_CURRENCY = "USD"


class UnknownCurrencyError(ValueError):
    """Raised for currencies not present in :data:`CURRENCIES`."""


def currency_decimals(currency: str) -> int:
    """Return the number of minor-unit decimal digits for ``currency``."""
    try:
        return CURRENCIES[currency]
    except KeyError as exc:
        raise UnknownCurrencyError(f"unknown currency: {currency!r}") from exc


def decimalize(value: object) -> Decimal:
    """Convert ``value`` to :class:`Decimal` without introducing binary noise.

    Floats are converted via their shortest decimal string representation rather
    than ``Decimal(float)`` so that e.g. ``0.1`` becomes ``Decimal('0.1')``.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a valid monetary amount")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise InvalidOperation("empty monetary amount")
        return Decimal(text)
    raise TypeError(f"cannot convert {type(value).__name__} to Decimal")


def quantize_amount(amount: object, currency: str) -> Decimal:
    """Round ``amount`` to the currency's minor unit using ROUND_HALF_EVEN."""
    decimals = currency_decimals(currency)
    value = decimalize(amount)
    quantum = Decimal(1).scaleb(-decimals)
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def to_minor_units(amount: object, currency: str) -> int:
    """Convert a major-unit amount to integer minor units with half-even rounding."""
    decimals = currency_decimals(currency)
    quantized = quantize_amount(amount, currency)
    return int(quantized.scaleb(decimals).to_integral_value(rounding=ROUND_HALF_EVEN))


def from_minor_units(minor: int, currency: str) -> Decimal:
    """Convert integer minor units to a Decimal major-unit amount."""
    decimals = currency_decimals(currency)
    value = Decimal(int(minor)).scaleb(-decimals)
    quantum = Decimal(1).scaleb(-decimals)
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def format_minor(minor: int, currency: str) -> str:
    """Render minor units as a human readable string, e.g. ``USD 12.34``."""
    decimals = currency_decimals(currency)
    return f"{currency} {from_minor_units(minor, currency):.{decimals}f}"
''',
    'worker/ledger.py': r'''"""SQLite ledger with tenant-scoped, atomic idempotent invoice posting.

Idempotency contract:
  * The idempotency key is scoped to ``(tenant_id, idempotency_key)``: different
    tenants may independently use the same key.
  * The transaction row, all ledger entries, and the idempotency record are
    written in one ``BEGIN IMMEDIATE`` SQLite transaction, so a partial write can
    never be observed and concurrent retries cannot create duplicates.
  * Replaying the same key with the same payload returns the stored transaction
    id. Replaying the same key with a different payload raises
    :class:`IdempotencyConflict`.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"

_BUSY_TIMEOUT_MS = 30000
_MAX_WRITE_SECONDS = 25.0


class LedgerError(RuntimeError):
    """Raised when the ledger cannot complete an operation."""


class IdempotencyConflict(LedgerError):
    """Raised when an idempotency key is reused with a different payload."""


@dataclass(frozen=True)
class LedgerEntry:
    """One double-entry ledger line in integer minor units."""

    account: str
    amount_minor: int
    currency: str


def _request_hash(invoice_id: str, entries: Sequence[LedgerEntry]) -> str:
    payload = {
        "invoice_id": invoice_id,
        "entries": [[e.account, int(e.amount_minor), e.currency] for e in entries],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Ledger:
    """File-backed SQLite ledger. Safe to share across threads."""

    def __init__(
        self,
        db_path: str | Path,
        migrations_dir: str | Path | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.migrations_dir = Path(migrations_dir) if migrations_dir is not None else MIGRATIONS_DIR
        db_file = Path(self.db_path)
        if db_file.parent and not db_file.parent.exists():
            db_file.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _apply_migrations(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            for path in sorted(self.migrations_dir.glob("*.sql")):
                version = path.name
                row = conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                ).fetchone()
                if row is not None:
                    continue
                sql = path.read_text(encoding="utf-8")
                conn.executescript(sql)
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, _utc_now()),
                )
        finally:
            conn.close()

    def record_invoice(
        self,
        tenant_id: str,
        invoice_id: str,
        idempotency_key: str,
        entries: Sequence[LedgerEntry],
    ) -> str:
        """Post an invoice transaction idempotently and return its transaction id."""
        if not tenant_id or not idempotency_key:
            raise LedgerError("tenant_id and idempotency_key are required")
        entry_list = list(entries)
        for entry in entry_list:
            if not isinstance(entry.amount_minor, int):
                raise LedgerError("amount_minor must be an integer number of minor units")
        req_hash = _request_hash(invoice_id, entry_list)
        deadline = time.monotonic() + _MAX_WRITE_SECONDS
        attempt = 0
        while True:
            attempt += 1
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT request_hash, response_json FROM idempotency_keys "
                    "WHERE tenant_id = ? AND idempotency_key = ?",
                    (tenant_id, idempotency_key),
                ).fetchone()
                if row is not None:
                    conn.execute("ROLLBACK")
                    if row[0] != req_hash:
                        raise IdempotencyConflict(
                            f"idempotency key {idempotency_key!r} for tenant {tenant_id!r} "
                            "was already used with a different payload"
                        )
                    return row[1]
                txn_id = "txn_" + uuid.uuid4().hex
                created_at = _utc_now()
                conn.execute(
                    "INSERT INTO ledger_transactions "
                    "(transaction_id, tenant_id, invoice_id, idempotency_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (txn_id, tenant_id, invoice_id, idempotency_key, created_at),
                )
                rows = [
                    (txn_id, e.account, int(e.amount_minor), e.currency)
                    for e in entry_list
                ]
                conn.executemany(
                    "INSERT INTO ledger_entries "
                    "(transaction_id, account, amount_minor, currency) VALUES (?, ?, ?, ?)",
                    rows,
                )
                conn.execute(
                    "INSERT INTO idempotency_keys "
                    "(tenant_id, idempotency_key, request_hash, response_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (tenant_id, idempotency_key, req_hash, txn_id, created_at),
                )
                conn.execute("COMMIT")
                return txn_id
            except IdempotencyConflict:
                raise
            except sqlite3.OperationalError as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                message = str(exc).lower()
                if ("locked" in message or "busy" in message) and time.monotonic() < deadline:
                    time.sleep(min(0.05, 0.002 * attempt))
                    continue
                raise LedgerError(f"ledger write failed: {exc}") from exc
            except sqlite3.IntegrityError as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                # A concurrent writer may have committed the same idempotency key
                # between our check and our insert. Re-read and reconcile.
                check = self._connect()
                try:
                    row = check.execute(
                        "SELECT request_hash, response_json FROM idempotency_keys "
                        "WHERE tenant_id = ? AND idempotency_key = ?",
                        (tenant_id, idempotency_key),
                    ).fetchone()
                finally:
                    check.close()
                if row is not None:
                    if row[0] != req_hash:
                        raise IdempotencyConflict(
                            f"idempotency key {idempotency_key!r} for tenant {tenant_id!r} "
                            "was already used with a different payload"
                        ) from exc
                    return row[1]
                raise LedgerError(f"ledger constraint violation: {exc}") from exc
            finally:
                conn.close()

    def entries_for(self, transaction_id: str) -> list[LedgerEntry]:
        """Return the ledger entries of a transaction in insertion order."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT account, amount_minor, currency FROM ledger_entries "
                "WHERE transaction_id = ? ORDER BY id ASC",
                (transaction_id,),
            ).fetchall()
        finally:
            conn.close()
        return [LedgerEntry(account=r[0], amount_minor=r[1], currency=r[2]) for r in rows]

    def transaction_count(self, tenant_id: str) -> int:
        """Return the number of transactions recorded for a tenant."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM ledger_transactions WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 0

    def idempotency_count(self, tenant_id: str) -> int:
        """Return the number of idempotency records stored for a tenant."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) FROM idempotency_keys WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
        finally:
            conn.close()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Release resources. Connections are opened per operation, so this is a no-op."""
        return None
''',
}


_T6_GO_HIDDEN = r'''package gateway_test

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"monorepo/gateway"
)

func newTestClient() *http.Client {
	return &http.Client{Timeout: 1200 * time.Millisecond}
}

func TestHidden_gateway_retry_body_reuse(t *testing.T) {
	var hits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&hits, 1)
		switch r.URL.Path {
		case "/flaky":
			if n < 3 {
				w.WriteHeader(http.StatusServiceUnavailable)
				io.WriteString(w, strings.Repeat("upstream busy ", 200))
				return
			}
			io.WriteString(w, "recovered-after-retries")
		case "/ok":
			io.WriteString(w, "ok")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer upstream.Close()
	p, err := gateway.NewProxy(gateway.Config{
		UpstreamURL:     upstream.URL,
		MaxIdleConns:    1,
		MaxConnsPerHost: 1,
		Retries:         2,
		BaseDelay:       time.Millisecond,
		MaxDelay:        4 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	srv := httptest.NewServer(p)
	defer srv.Close()
	client := newTestClient()

	resp, err := client.Get(srv.URL + "/flaky")
	if err != nil {
		t.Fatalf("retry request failed (upstream body was likely not closed/drained): %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || string(body) != "recovered-after-retries" {
		t.Fatalf("retry result: status=%d body=%q", resp.StatusCode, body)
	}
	if got := atomic.LoadInt32(&hits); got != 3 {
		t.Fatalf("expected 3 upstream attempts, got %d", got)
	}
	// With MaxConnsPerHost=1 the only pooled connection must be reusable now.
	resp2, err := client.Get(srv.URL + "/ok")
	if err != nil {
		t.Fatalf("follow-up request failed: %v", err)
	}
	body2, _ := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != 200 || string(body2) != "ok" {
		t.Fatalf("follow-up request: status=%d body=%q", resp2.StatusCode, body2)
	}
}

func TestHidden_gateway_non200_body_forward(t *testing.T) {
	var failHits int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/missing":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusNotFound)
			io.WriteString(w, `{"error":"resource-missing-body"}`)
		case "/always-fail":
			atomic.AddInt32(&failHits, 1)
			w.WriteHeader(http.StatusInternalServerError)
			io.WriteString(w, strings.Repeat("fatal upstream body ", 100))
		case "/ok":
			io.WriteString(w, "ok")
		default:
			io.WriteString(w, "root")
		}
	}))
	defer upstream.Close()
	p, err := gateway.NewProxy(gateway.Config{
		UpstreamURL:     upstream.URL,
		MaxIdleConns:    1,
		MaxConnsPerHost: 1,
		Retries:         2,
		BaseDelay:       time.Millisecond,
		MaxDelay:        4 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	srv := httptest.NewServer(p)
	defer srv.Close()
	client := newTestClient()

	resp, err := client.Get(srv.URL + "/missing")
	if err != nil {
		t.Fatalf("404 request failed: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 404 {
		t.Fatalf("404 status not forwarded: got %d", resp.StatusCode)
	}
	if string(body) != `{"error":"resource-missing-body"}` {
		t.Fatalf("404 body not forwarded: got %q", body)
	}

	// After exhausting retries on 500s the proxy must return 502 and leave the
	// pooled connection reusable for the next request.
	resp2, err := client.Get(srv.URL + "/always-fail")
	if err != nil {
		t.Fatalf("exhausted-retry request failed: %v", err)
	}
	io.Copy(io.Discard, resp2.Body)
	resp2.Body.Close()
	if resp2.StatusCode != http.StatusBadGateway {
		t.Fatalf("expected 502 after retries exhausted, got %d", resp2.StatusCode)
	}
	if got := atomic.LoadInt32(&failHits); got != 3 {
		t.Fatalf("expected 3 attempts for always-fail, got %d", got)
	}

	resp3, err := client.Get(srv.URL + "/ok")
	if err != nil {
		t.Fatalf("request after failed retries blocked/corrupted pool: %v", err)
	}
	body3, _ := io.ReadAll(resp3.Body)
	resp3.Body.Close()
	if resp3.StatusCode != 200 || string(body3) != "ok" {
		t.Fatalf("post-failure request: status=%d body=%q", resp3.StatusCode, body3)
	}
}

func TestHidden_gateway_backoff_jitter_cap(t *testing.T) {
	p, err := gateway.NewProxy(gateway.Config{
		UpstreamURL: "http://127.0.0.1:1",
		BaseDelay:   2 * time.Millisecond,
		MaxDelay:    50 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	distinct := map[time.Duration]bool{}
	var sum0 int64
	const samples0 = 400
	for i := 0; i < samples0; i++ {
		d := p.Backoff(0)
		if d < 0 || d > 2*time.Millisecond {
			t.Fatalf("Backoff(0)=%v outside full-jitter range [0, 2ms]", d)
		}
		distinct[d] = true
		sum0 += int64(d)
	}
	if len(distinct) < 2 {
		t.Fatalf("Backoff(0) has no jitter (always %v)", distinct)
	}
	var sum3 int64
	const samples3 = 400
	for i := 0; i < samples3; i++ {
		d := p.Backoff(3)
		if d < 0 || d > 16*time.Millisecond {
			t.Fatalf("Backoff(3)=%v outside [0, 16ms]", d)
		}
		sum3 += int64(d)
	}
	mean0 := float64(sum0) / samples0
	mean3 := float64(sum3) / samples3
	if mean3 <= mean0*2 {
		t.Fatalf("backoff does not grow exponentially: mean(0)=%.2fms mean(3)=%.2fms", mean0/1e6, mean3/1e6)
	}
	var sum10 int64
	const samples10 = 300
	for i := 0; i < samples10; i++ {
		d := p.Backoff(10)
		if d < 0 || d > 50*time.Millisecond {
			t.Fatalf("Backoff(10)=%v exceeds MaxDelay cap 50ms", d)
		}
		sum10 += int64(d)
	}
	mean10 := float64(sum10) / samples10
	if mean10 <= mean3 {
		t.Fatalf("backoff should keep growing until cap: mean(3)=%.2fms mean(10)=%.2fms", mean3/1e6, mean10/1e6)
	}
	for _, attempt := range []int{20, 31, 62, 100} {
		for i := 0; i < 50; i++ {
			d := p.Backoff(attempt)
			if d < 0 || d > 50*time.Millisecond {
				t.Fatalf("Backoff(%d)=%v exceeds cap or overflowed", attempt, d)
			}
		}
	}
}
'''


_T6_PY_HIDDEN = r'''"""Hidden integration checks for the Python billing worker.

Each check is printed as:
  ZZCHECK <name> PASS
  ZZCHECK <name> FAIL <one-line detail>
The grader runs this file from the repository root.
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import traceback
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worker.config import deep_merge, load_config
from worker.currency import (
    UnknownCurrencyError,
    decimalize,
    from_minor_units,
    quantize_amount,
    to_minor_units,
)
from worker.billing import (
    LineItem,
    allocate_minor,
    billing_day_windows,
    compute_invoice,
    compute_invoice_for_jurisdiction,
    local_day_window_utc,
    window_duration_hours,
)
from worker.ledger import IdempotencyConflict, Ledger, LedgerEntry


def check_config_deep_merge():
    cfg = load_config("prod")
    assert cfg["service"] == "billing-worker"
    assert cfg["environment"] == "prod"
    assert cfg["retry"]["max_attempts"] == 6, cfg["retry"]
    assert cfg["retry"]["base_delay_ms"] == 250, cfg["retry"]
    assert cfg["retry"]["max_delay_ms"] == 12000, cfg["retry"]
    assert cfg["retry"]["jitter"] is True, cfg["retry"]
    assert cfg["retry"]["retry_on_status"] == [429, 500, 502, 503, 504], cfg["retry"]
    assert cfg["tax"]["default_rate"] == "0.0", cfg["tax"]
    assert cfg["tax"]["rounding"] == "half_even", cfg["tax"]
    assert cfg["tax"]["jurisdictions"] == {
        "US": "0.0875", "DE": "0.19", "JP": "0.10", "GB": "0.20", "FR": "0.20", "NY": "0.08875",
    }, cfg["tax"]["jurisdictions"]
    assert cfg["ledger"]["db_path"] == "/var/lib/billing/ledger.db"
    assert cfg["ledger"]["busy_timeout_ms"] == 30000
    assert cfg["ledger"]["currency_decimals"]["JPY"] == 0
    assert cfg["ledger"]["currency_decimals"]["KWD"] == 3
    assert cfg["ledger"]["currency_decimals"]["USD"] == 2
    assert cfg["http"]["listen_addr"] == "0.0.0.0:8443"
    assert cfg["http"]["read_timeout_ms"] == 2500
    # Returned configs must be independent of subsequent loads.
    cfg2 = load_config("prod")
    cfg2["retry"]["max_attempts"] = 99
    cfg2["tax"]["jurisdictions"]["US"] = "0.5"
    fresh = load_config("prod")
    assert fresh["retry"]["max_attempts"] == 6
    assert fresh["tax"]["jurisdictions"]["US"] == "0.0875"
    # deep_merge is recursive, pure, and replaces lists.
    base = {"a": {"b": 1, "c": {"d": 2}}, "l": [1, 2], "s": "x"}
    over = {"a": {"c": {"e": 3}, "f": 4}, "l": [9]}
    merged = deep_merge(base, over)
    assert merged == {"a": {"b": 1, "c": {"d": 2, "e": 3}, "f": 4}, "l": [9], "s": "x"}, merged
    assert base == {"a": {"b": 1, "c": {"d": 2}}, "l": [1, 2], "s": "x"}, "deep_merge mutated base"
    assert over == {"a": {"c": {"e": 3}, "f": 4}, "l": [9]}, "deep_merge mutated override"


def check_currency_rounding():
    cases = [
        ("USD", "2.675", "2.68"),
        ("USD", "2.345", "2.34"),
        ("USD", "1.005", "1.00"),
        ("EUR", "0.125", "0.12"),
        ("EUR", "0.135", "0.14"),
        ("JPY", "100.5", "100"),
        ("JPY", "101.5", "102"),
        ("JPY", "12.5", "12"),
        ("KWD", "1.2345", "1.234"),
        ("KWD", "1.2355", "1.236"),
    ]
    for cur, raw, want in cases:
        got = quantize_amount(Decimal(raw), cur)
        assert got == Decimal(want), f"quantize_amount({raw}, {cur}) = {got}, want {want}"
        assert str(got) == want, f"scale mismatch for {cur} {raw}: {got}"
    assert to_minor_units(Decimal("2.675"), "USD") == 268
    assert to_minor_units(Decimal("100.5"), "JPY") == 100
    assert to_minor_units(Decimal("1.2345"), "KWD") == 1234
    assert to_minor_units("0.005", "USD") == 0
    assert to_minor_units("0.015", "USD") == 2
    assert from_minor_units(1234, "KWD") == Decimal("1.234")
    assert from_minor_units(-5, "USD") == Decimal("-0.05")
    assert decimalize(0.1) == Decimal("0.1")
    assert decimalize("2.675") == Decimal("2.675")
    try:
        quantize_amount(Decimal("1"), "XYZ")
    except UnknownCurrencyError:
        pass
    else:
        raise AssertionError("unknown currency must raise UnknownCurrencyError")


def check_billing_tax_splits():
    # Largest remainder with equal weights: 100 cents over [100,100,100] -> [34,33,33].
    assert allocate_minor(100, [100, 100, 100]) == [34, 33, 33]
    assert allocate_minor(163, [268, 1000, 2000]) == [13, 50, 100]
    assert allocate_minor(0, [5, 5]) == [0, 0]
    assert allocate_minor(-100, [100, 100, 100]) == [-34, -33, -33]
    assert sum(allocate_minor(7, [1, 2, 3, 4])) == 7

    lines = [LineItem(f"u{i}", Decimal("1.00"), "USD") for i in range(3)]
    inv = compute_invoice(lines, "0.3333")
    assert [l.tax_minor for l in inv.lines] == [34, 33, 33], [l.tax_minor for l in inv.lines]
    assert [l.total_minor for l in inv.lines] == [134, 133, 133]
    assert inv.subtotal_minor == {"USD": 300}
    assert inv.tax_minor == {"USD": 100}
    assert inv.total_minor == {"USD": 400}
    assert sum(l.tax_minor for l in inv.lines) == inv.tax_minor["USD"]

    multi = [
        LineItem("usd-a", Decimal("2.675"), "USD"),
        LineItem("jpy-a", Decimal("100.5"), "JPY"),
        LineItem("usd-b", Decimal("10.00"), "USD"),
        LineItem("kwd-a", Decimal("1.2345"), "KWD"),
        LineItem("eur-a", Decimal("0.125"), "EUR"),
        LineItem("usd-c", Decimal("20.00"), "USD"),
        LineItem("jpy-b", Decimal("1000"), "JPY"),
        LineItem("kwd-b", Decimal("2.000"), "KWD"),
        LineItem("eur-b", Decimal("0.135"), "EUR"),
        LineItem("jpy-c", Decimal("500.4"), "JPY"),
    ]
    inv = compute_invoice(multi, "0.05")
    got_lines = [(l.sku, l.currency, l.subtotal_minor, l.tax_minor, l.total_minor) for l in inv.lines]
    want_lines = [
        ("usd-a", "USD", 268, 13, 281),
        ("jpy-a", "JPY", 100, 5, 105),
        ("usd-b", "USD", 1000, 50, 1050),
        ("kwd-a", "KWD", 1234, 62, 1296),
        ("eur-a", "EUR", 12, 0, 12),
        ("usd-c", "USD", 2000, 100, 2100),
        ("jpy-b", "JPY", 1000, 50, 1050),
        ("kwd-b", "KWD", 2000, 100, 2100),
        ("eur-b", "EUR", 14, 1, 15),
        ("jpy-c", "JPY", 500, 25, 525),
    ]
    assert got_lines == want_lines, f"line totals:\n got={got_lines}\nwant={want_lines}"
    assert inv.subtotal_minor == {"USD": 3268, "JPY": 1600, "KWD": 3234, "EUR": 26}, inv.subtotal_minor
    assert inv.tax_minor == {"USD": 163, "JPY": 80, "KWD": 162, "EUR": 1}, inv.tax_minor
    assert inv.total_minor == {"USD": 3431, "JPY": 1680, "KWD": 3396, "EUR": 27}, inv.total_minor
    for cur in inv.tax_minor:
        line_sum = sum(l.tax_minor for l in inv.lines if l.currency == cur)
        assert line_sum == inv.tax_minor[cur], f"{cur}: allocated {line_sum} != tax total {inv.tax_minor[cur]}"
        sub_sum = sum(l.subtotal_minor for l in inv.lines if l.currency == cur)
        assert sub_sum == inv.subtotal_minor[cur]

    # Prod config integration: US override rate 0.0875, DE preserved from defaults.
    cfg = load_config("prod")
    usd = [LineItem("plan", Decimal("100.00"), "USD")]
    us_inv = compute_invoice_for_jurisdiction(usd, "US", cfg)
    assert us_inv.tax_minor == {"USD": 875}, us_inv.tax_minor
    de_inv = compute_invoice_for_jurisdiction(usd, "DE", cfg)
    assert de_inv.tax_minor == {"USD": 1900}, de_inv.tax_minor
    jp_inv = compute_invoice_for_jurisdiction([LineItem("plan", Decimal("10000"), "JPY")], "JP", cfg)
    assert jp_inv.tax_minor == {"JPY": 1000}, jp_inv.tax_minor
    try:
        compute_invoice_for_jurisdiction(usd, "ZZ", cfg)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown jurisdiction must raise KeyError")


def check_billing_dst_windows():
    utc = timezone.utc
    s, e = local_day_window_utc(date(2026, 3, 8), "America/New_York")
    assert s == datetime(2026, 3, 8, 5, 0, tzinfo=utc), f"spring start {s}"
    assert e == datetime(2026, 3, 9, 4, 0, tzinfo=utc), f"spring end {e}"
    assert e - s == timedelta(hours=23)
    assert window_duration_hours(s, e) == 23.0

    s, e = local_day_window_utc("2026-11-01", "America/New_York")
    assert s == datetime(2026, 11, 1, 4, 0, tzinfo=utc), f"fall start {s}"
    assert e == datetime(2026, 11, 2, 5, 0, tzinfo=utc), f"fall end {e}"
    assert e - s == timedelta(hours=25)
    assert window_duration_hours(s, e) == 25.0

    s, e = local_day_window_utc(date(2026, 6, 15), "America/New_York")
    assert s == datetime(2026, 6, 15, 4, 0, tzinfo=utc)
    assert e == datetime(2026, 6, 16, 4, 0, tzinfo=utc)
    assert e - s == timedelta(hours=24)

    # Europe/Berlin spring forward 2026-03-29: 23h local day.
    s, e = local_day_window_utc(date(2026, 3, 29), "Europe/Berlin")
    assert s == datetime(2026, 3, 28, 23, 0, tzinfo=utc), f"berlin spring start {s}"
    assert e == datetime(2026, 3, 29, 22, 0, tzinfo=utc), f"berlin spring end {e}"
    assert e - s == timedelta(hours=23)

    wins = billing_day_windows(date(2026, 3, 6), 5, "America/New_York")
    hours = [window_duration_hours(s, e) for _, s, e in wins]
    assert hours == [24, 24, 23, 24, 24], f"spring week hours {hours}"
    for i in range(len(wins) - 1):
        assert wins[i][2] == wins[i + 1][1], f"gap/overlap between {wins[i][0]} and {wins[i+1][0]}"
    assert wins[2][1] == datetime(2026, 3, 8, 5, 0, tzinfo=utc)
    assert wins[2][2] == datetime(2026, 3, 9, 4, 0, tzinfo=utc)
    assert wins[3][1] == datetime(2026, 3, 9, 4, 0, tzinfo=utc)

    fwins = billing_day_windows(date(2026, 10, 31), 3, "America/New_York")
    fhours = [window_duration_hours(s, e) for _, s, e in fwins]
    assert fhours == [24, 25, 24], f"fall week hours {fhours}"
    for i in range(len(fwins) - 1):
        assert fwins[i][2] == fwins[i + 1][1]
    assert fwins[0][2] == datetime(2026, 11, 1, 4, 0, tzinfo=utc)
    assert fwins[1][2] == datetime(2026, 11, 2, 5, 0, tzinfo=utc)

    def hourly_slices(start, end):
        cur = start
        n = 0
        while cur < end:
            cur = cur + timedelta(hours=1)
            n += 1
        return n

    assert hourly_slices(*local_day_window_utc(date(2026, 3, 8), "America/New_York")) == 23
    assert hourly_slices(*local_day_window_utc(date(2026, 11, 1), "America/New_York")) == 25
    assert hourly_slices(*local_day_window_utc(date(2026, 6, 15), "America/New_York")) == 24


def check_ledger_idempotency_scope():
    tmp = tempfile.mkdtemp(prefix="ledger-scope-")
    db = os.path.join(tmp, "ledger.db")
    led = Ledger(db)
    entries_a = [
        LedgerEntry("ar:customer", 10750, "USD"),
        LedgerEntry("revenue:subscription", -10000, "USD"),
        LedgerEntry("tax:payable", -750, "USD"),
    ]
    txn_a = led.record_invoice("tenant_a", "INV-1", "same-key", entries_a)
    assert isinstance(txn_a, str) and txn_a
    txn_a2 = led.record_invoice("tenant_a", "INV-1", "same-key", entries_a)
    assert txn_a2 == txn_a, f"replay returned {txn_a2}, want {txn_a}"
    assert led.transaction_count("tenant_a") == 1
    assert led.idempotency_count("tenant_a") == 1
    assert led.entries_for(txn_a) == entries_a

    entries_b = [
        LedgerEntry("ar:customer", 2200, "EUR"),
        LedgerEntry("revenue:usage", -2000, "EUR"),
        LedgerEntry("tax:payable", -200, "EUR"),
    ]
    txn_b = led.record_invoice("tenant_b", "INV-9", "same-key", entries_b)
    assert txn_b != txn_a
    assert led.transaction_count("tenant_b") == 1
    assert led.idempotency_count("tenant_b") == 1
    assert led.entries_for(txn_b) == entries_b

    # Same tenant + key with changed payload must conflict and record nothing.
    try:
        led.record_invoice("tenant_a", "INV-1", "same-key", entries_b)
        raise AssertionError("changed entries must raise IdempotencyConflict")
    except IdempotencyConflict:
        pass
    try:
        led.record_invoice("tenant_a", "INV-2", "same-key", entries_a)
        raise AssertionError("changed invoice id must raise IdempotencyConflict")
    except IdempotencyConflict:
        pass
    assert led.transaction_count("tenant_a") == 1
    assert led.idempotency_count("tenant_a") == 1

    # Persistence across reopen.
    led2 = Ledger(db)
    assert led2.record_invoice("tenant_a", "INV-1", "same-key", entries_a) == txn_a
    assert led2.transaction_count("tenant_a") == 1
    assert led2.entries_for(txn_a) == entries_a


def check_ledger_concurrent_idempotency():
    tmp = tempfile.mkdtemp(prefix="ledger-conc-")
    db = os.path.join(tmp, "ledger.db")
    led = Ledger(db)
    entries = [
        LedgerEntry("ar:customer", 5500, "USD"),
        LedgerEntry("revenue:usage", -5000, "USD"),
        LedgerEntry("tax:payable", -500, "USD"),
    ]
    workers = 8
    barrier = threading.Barrier(workers)
    results = []
    errors = []
    lock = threading.Lock()

    def run(i):
        try:
            barrier.wait(timeout=10)
            txn = led.record_invoice("tenant_c", "INV-C-1", "race-key", entries)
            with lock:
                results.append(txn)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "concurrent ledger calls hung"
    assert not errors, f"concurrent retries raised: {errors}"
    assert len(results) == workers, f"expected {workers} results, got {len(results)}"
    assert len(set(results)) == 1, f"concurrent retries returned different txns: {results}"
    txn = results[0]
    assert led.transaction_count("tenant_c") == 1, f"transaction_count={led.transaction_count('tenant_c')}"
    assert led.idempotency_count("tenant_c") == 1
    got_entries = led.entries_for(txn)
    assert got_entries == entries, f"entries mismatch: {got_entries}"

    # Concurrent different tenants using the same key must all succeed independently.
    barrier2 = threading.Barrier(6)
    txns = {}
    errors2 = []

    def run_tenant(i):
        try:
            barrier2.wait(timeout=10)
            e = [LedgerEntry("ar:customer", 1000 + i, "USD"), LedgerEntry("revenue", -(1000 + i), "USD")]
            txn = led.record_invoice(f"tenant_t{i}", f"INV-T{i}", "shared-key", e)
            with lock:
                txns[i] = (txn, e)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors2.append(f"{type(exc).__name__}: {exc}")

    threads2 = [threading.Thread(target=run_tenant, args=(i,)) for i in range(6)]
    for t in threads2:
        t.start()
    for t in threads2:
        t.join(timeout=30)
    assert not errors2, f"cross-tenant concurrent calls raised: {errors2}"
    assert len(txns) == 6
    assert len({v[0] for v in txns.values()}) == 6
    for i, (txn, e) in txns.items():
        assert led.transaction_count(f"tenant_t{i}") == 1
        assert led.entries_for(txn) == e

    # Concurrent conflicting payloads under one key: exactly one transaction wins.
    entries_alt = [
        LedgerEntry("ar:customer", 9900, "USD"),
        LedgerEntry("revenue:usage", -9000, "USD"),
        LedgerEntry("tax:payable", -900, "USD"),
    ]
    barrier3 = threading.Barrier(6)
    ok_results = []
    conflicts = []
    errors3 = []

    def run_conflict(i):
        try:
            barrier3.wait(timeout=10)
            e = entries if i % 2 == 0 else entries_alt
            try:
                txn = led.record_invoice("tenant_conf", "INV-X", "conflict-key", e)
                with lock:
                    ok_results.append((txn, e))
            except IdempotencyConflict:
                with lock:
                    conflicts.append(i)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors3.append(f"{type(exc).__name__}: {exc}")

    threads3 = [threading.Thread(target=run_conflict, args=(i,)) for i in range(6)]
    for t in threads3:
        t.start()
    for t in threads3:
        t.join(timeout=30)
    assert not errors3, f"conflicting concurrent calls raised unexpected errors: {errors3}"
    assert len(ok_results) >= 1
    winning_txn = ok_results[0][0]
    winning_entries = ok_results[0][1]
    for txn, e in ok_results:
        assert txn == winning_txn, "same-payload callers must observe one txn"
        assert e == winning_entries, "different payload must not share a txn"
    assert len(ok_results) + len(conflicts) == 6
    assert led.transaction_count("tenant_conf") == 1
    assert led.idempotency_count("tenant_conf") == 1
    assert led.entries_for(winning_txn) == winning_entries


def check_end_to_end_invoice_flow():
    cfg = load_config("prod")
    lines = [
        LineItem("seat-monthly", Decimal("2.675"), "USD", "Seat"),
        LineItem("usage-pack", Decimal("10.00"), "USD", "Usage"),
        LineItem("storage-eu", Decimal("19.995"), "EUR", "Storage"),
    ]
    inv = compute_invoice_for_jurisdiction(lines, "DE", cfg)
    assert [(l.sku, l.currency, l.subtotal_minor, l.tax_minor, l.total_minor) for l in inv.lines] == [
        ("seat-monthly", "USD", 268, 51, 319),
        ("usage-pack", "USD", 1000, 190, 1190),
        ("storage-eu", "EUR", 2000, 380, 2380),
    ], [(l.sku, l.currency, l.subtotal_minor, l.tax_minor, l.total_minor) for l in inv.lines]
    assert inv.subtotal_minor == {"USD": 1268, "EUR": 2000}
    assert inv.tax_minor == {"USD": 241, "EUR": 380}
    assert inv.total_minor == {"USD": 1509, "EUR": 2380}

    entries = []
    for cur in sorted(inv.subtotal_minor):
        entries.append(LedgerEntry(f"ar:customer:{cur}", inv.total_minor[cur], cur))
        entries.append(LedgerEntry(f"revenue:invoice:{cur}", -inv.subtotal_minor[cur], cur))
        entries.append(LedgerEntry(f"tax:payable:{cur}", -inv.tax_minor[cur], cur))
    for cur in inv.subtotal_minor:
        net = sum(e.amount_minor for e in entries if e.currency == cur)
        assert net == 0, f"ledger entries for {cur} do not balance: {net}"

    tmp = tempfile.mkdtemp(prefix="ledger-e2e-")
    led = Ledger(os.path.join(tmp, "ledger.db"))
    barrier = threading.Barrier(4)
    txns = []
    errors = []
    lock = threading.Lock()

    def post(i):
        try:
            barrier.wait(timeout=10)
            txn = led.record_invoice("tenant_e2e", "INV-E2E-2026-03", "e2e-key-2026-03", entries)
            with lock:
                txns.append(txn)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=post, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors, errors
    assert len(txns) == 4 and len(set(txns)) == 1
    assert led.transaction_count("tenant_e2e") == 1
    assert led.entries_for(txns[0]) == entries

    # DST window sanity in the same integration context.
    s, e = local_day_window_utc(date(2026, 3, 8), cfg["billing"]["timezone"])
    assert e - s == timedelta(hours=23)
    assert sum(l.tax_minor for l in inv.lines if l.currency == "USD") == inv.tax_minor["USD"]


CHECKS = [
    ("config_deep_merge", check_config_deep_merge),
    ("currency_rounding", check_currency_rounding),
    ("billing_tax_splits", check_billing_tax_splits),
    ("billing_dst_windows", check_billing_dst_windows),
    ("ledger_idempotency_scope", check_ledger_idempotency_scope),
    ("ledger_concurrent_idempotency", check_ledger_concurrent_idempotency),
    ("end_to_end_invoice_flow", check_end_to_end_invoice_flow),
]


def main():
    for name, fn in CHECKS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}".replace("\n", " ").replace("\r", " ")
            if len(msg) > 600:
                msg = msg[:600]
            print(f"ZZCHECK {name} FAIL {msg}")
        else:
            print(f"ZZCHECK {name} PASS")


if __name__ == "__main__":
    main()
'''


_T6_GO_CHECKS: list[tuple[str, float]] = [
    ("gateway_retry_body_reuse", 1.0),
    ("gateway_non200_body_forward", 1.0),
    ("gateway_backoff_jitter_cap", 1.0),
]

_T6_PY_CHECKS: list[tuple[str, float]] = [
    ("config_deep_merge", 1.0),
    ("currency_rounding", 1.0),
    ("billing_tax_splits", 1.0),
    ("billing_dst_windows", 1.0),
    ("ledger_idempotency_scope", 1.0),
    ("ledger_concurrent_idempotency", 1.0),
    ("end_to_end_invoice_flow", 1.0),
]

_T6_ALL_CHECKS: list[tuple[str, float]] = _T6_GO_CHECKS + _T6_PY_CHECKS


def _extract_go_fail(out: str, test_name: str) -> str:
    collected: list[str] = []
    capturing = False
    for line in out.splitlines():
        if re.match(rf"^\s*---\s+FAIL:\s+{re.escape(test_name)}\b", line):
            break
        if re.match(rf"^=== RUN\s+{re.escape(test_name)}$", line):
            capturing = True
            continue
        if capturing:
            if line.startswith("=== RUN") or line.startswith("--- PASS") or line.startswith("--- FAIL"):
                break
            if line.strip():
                collected.append(line.strip())
    return "\n".join(collected)[-500:]


def _grade_t6(workdir: Path) -> list[CheckResult]:
    results: dict[str, CheckResult] = {}
    tmp = Path(tempfile.mkdtemp(prefix="deep-eng-v2-t6-eval-"))
    try:
        eval_dir = tmp / "repo"
        shutil.copytree(
            Path(workdir),
            eval_dir,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
        )
        gw_dir = eval_dir / "gateway"
        gw_dir.mkdir(parents=True, exist_ok=True)
        (gw_dir / "zz_hidden_adversarial_test.go").write_text(_T6_GO_HIDDEN, encoding="utf-8")
        (eval_dir / "zz_hidden_worker_test.py").write_text(_T6_PY_HIDDEN, encoding="utf-8")

        go = find_go()
        if not go or not (eval_dir / "go.mod").exists():
            detail = "go toolchain not found" if not go else "go.mod missing in workspace"
            for name, pts in _T6_GO_CHECKS:
                results[name] = CheckResult(name=name, passed=False, detail=detail, points=pts)
        else:
            cmd = [
                go, "test", "-race", "-count=1", "-v", "-timeout=45s",
                "-run", "^TestHidden", "./gateway/...",
            ]
            proc = run_cmd(cmd, eval_dir, timeout=60.0, env=go_env())
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            status: dict[str, str] = {}
            pat = re.compile(r"^---\s+(PASS|FAIL|SKIP):\s+(TestHidden\S*)", re.MULTILINE)
            for m in pat.finditer(out):
                status[m.group(2).split("/")[0]] = m.group(1)
            tail = out.strip()[-1200:]
            for name, pts in _T6_GO_CHECKS:
                tname = f"TestHidden_{name}"
                st = status.get(tname)
                if st == "PASS":
                    results[name] = CheckResult(name=name, passed=True, detail="", points=pts)
                elif st == "FAIL":
                    detail = _extract_go_fail(out, tname) or "test failed"
                    results[name] = CheckResult(name=name, passed=False, detail=detail[:500], points=pts)
                else:
                    results[name] = CheckResult(
                        name=name,
                        passed=False,
                        detail=f"go hidden test {tname} did not run (exit={proc.returncode}): {tail}",
                        points=pts,
                    )

        py_proc = run_cmd(
            [sys.executable, "-B", "zz_hidden_worker_test.py"],
            eval_dir,
            timeout=60.0,
            env={"PYTHONPATH": str(eval_dir)},
        )
        py_out = (py_proc.stdout or "") + "\n" + (py_proc.stderr or "")
        py_status: dict[str, tuple[bool, str]] = {}
        for line in py_out.splitlines():
            if not line.startswith("ZZCHECK "):
                continue
            rest = line[len("ZZCHECK "):]
            parts = rest.split(" ", 2)
            if len(parts) < 2:
                continue
            name, verdict = parts[0], parts[1]
            detail = parts[2] if len(parts) > 2 else ""
            py_status[name] = (verdict == "PASS", detail)
        py_tail = py_out.strip()[-800:]
        for name, pts in _T6_PY_CHECKS:
            if name in py_status:
                passed, detail = py_status[name]
                results[name] = CheckResult(name=name, passed=passed, detail="" if passed else detail[:500], points=pts)
            else:
                results[name] = CheckResult(
                    name=name,
                    passed=False,
                    detail=f"python hidden check did not report (exit={py_proc.returncode}): {py_tail}",
                    points=pts,
                )
    except Exception as exc:  # noqa: BLE001
        for name, pts in _T6_ALL_CHECKS:
            results.setdefault(
                name,
                CheckResult(name=name, passed=False, detail=f"{type(exc).__name__}: {exc}", points=pts),
            )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return [results[name] for name, _ in _T6_ALL_CHECKS]



SYSTEMS_TASKS: list[TaskSpec] = [
    TaskSpec(
        id="bytecode_vm_jit_gc",
        tier="systems",
        title="Mini-language bytecode VM: shared upvalues, tail calls, exception unwinding, stress GC",
        points=20,
        files=_T3_STARTER,
        oracle_files=_T3_ORACLE,
        grade=_grade_t3,
    ),
    TaskSpec(
        id="lsm_btree_tx_engine",
        tier="systems",
        title="LSM-tree storage engine: snapshots, leveled compaction, Bloom filters, WAL/SSTable recovery",
        points=20,
        files=_T4_STARTER,
        oracle_files=_T4_ORACLE,
        grade=_grade_t4,
    ),
    TaskSpec(
        id="async_crdt_collab_sync",
        tier="systems",
        title="RGA text CRDT: causal buffering, deterministic ordering, vector-clock delta sync",
        points=15,
        files=_T5_STARTER,
        oracle_files=_T5_ORACLE,
        grade=_grade_t5,
    ),
    TaskSpec(
        id="monorepo_200k_rootcause",
        tier="systems",
        title="Polyglot billing monorepo root-cause: gateway pooling/backoff, Decimal tax, DST, idempotent ledger, config merge",
        points=10,
        files=_T6_STARTER,
        oracle_files=_T6_ORACLE,
        grade=_grade_t6,
    ),
]
