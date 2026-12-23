"""3D graphics & geometry tasks for deep-eng-v2 (35 points total).

Task 1: voxel_csg_raytracer (20 pts, Go module `csg3d`) — exact CSG interval Boolean
algebra on analytic primitives with affine transforms, SAH BVH with a node-visit budget,
physically based ray optics (Fresnel/Snell/TIR/Beer-Lambert/shadow bias), watertight
marching-tetrahedra meshing with OBJ/STL export, and a deterministic canonical PPM render.

Task 2: pbr_shader_rasterizer (15 pts, Go module `raster3d`) — right-handed camera and
perspective matrices, homogeneous Sutherland-Hodgman near-plane/frustum clipping,
perspective-correct top-left z-buffered rasterization, Cook-Torrance GGX PBR shading with
ACES/sRGB tone mapping, directional shadow mapping with depth/normal bias and 3x3 PCF,
and a deterministic canonical PBR render checked by PSNR against an embedded reference.
"""
from __future__ import annotations

from pathlib import Path

from .models import CheckResult, TaskSpec, grade_with_hidden_go


_T1_STARTER: dict[str, str] = {
    "go.mod": r'''module csg3d

go 1.21
''',
    "vec3.go": r'''package csg3d

import "math"

// Vec3 is a 3D vector of float64 components.
type Vec3 struct {
	X, Y, Z float64
}

// V constructs a Vec3.
func V(x, y, z float64) Vec3 { return Vec3{x, y, z} }

func (v Vec3) Add(o Vec3) Vec3    { return Vec3{v.X + o.X, v.Y + o.Y, v.Z + o.Z} }
func (v Vec3) Sub(o Vec3) Vec3    { return Vec3{v.X - o.X, v.Y - o.Y, v.Z - o.Z} }
func (v Vec3) Mul(s float64) Vec3 { return Vec3{v.X * s, v.Y * s, v.Z * s} }
func (v Vec3) Div(s float64) Vec3 { return Vec3{v.X / s, v.Y / s, v.Z / s} }
func (v Vec3) MulV(o Vec3) Vec3   { return Vec3{v.X * o.X, v.Y * o.Y, v.Z * o.Z} }
func (v Vec3) Neg() Vec3          { return Vec3{-v.X, -v.Y, -v.Z} }

func (v Vec3) Dot(o Vec3) float64 { return v.X*o.X + v.Y*o.Y + v.Z*o.Z }

func (v Vec3) Cross(o Vec3) Vec3 {
	return Vec3{
		v.Y*o.Z - v.Z*o.Y,
		v.Z*o.X - v.X*o.Z,
		v.X*o.Y - v.Y*o.X,
	}
}

func (v Vec3) LengthSq() float64 { return v.Dot(v) }
func (v Vec3) Length() float64   { return math.Sqrt(v.LengthSq()) }

func (v Vec3) Normalize() Vec3 {
	l := v.Length()
	if l == 0 {
		return Vec3{}
	}
	return v.Div(l)
}

// Reflect reflects direction v about unit normal n (v pointing toward the surface).
func (v Vec3) Reflect(n Vec3) Vec3 {
	return v.Sub(n.Mul(2 * v.Dot(n)))
}

func (v Vec3) Abs() Vec3 {
	return Vec3{math.Abs(v.X), math.Abs(v.Y), math.Abs(v.Z)}
}

func (v Vec3) Min(o Vec3) Vec3 {
	return Vec3{math.Min(v.X, o.X), math.Min(v.Y, o.Y), math.Min(v.Z, o.Z)}
}

func (v Vec3) Max(o Vec3) Vec3 {
	return Vec3{math.Max(v.X, o.X), math.Max(v.Y, o.Y), math.Max(v.Z, o.Z)}
}

// Comp returns component i (0=X, 1=Y, 2=Z).
func (v Vec3) Comp(i int) float64 {
	switch i {
	case 0:
		return v.X
	case 1:
		return v.Y
	default:
		return v.Z
	}
}

// Mat3 is a 3x3 matrix stored row-major.
type Mat3 [3][3]float64

func (m Mat3) MulVec(v Vec3) Vec3 {
	return Vec3{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z,
	}
}

// Mat4 is a 4x4 matrix stored row-major and applied to column vectors: v' = M * v.
type Mat4 [4][4]float64

func Identity() Mat4 {
	var m Mat4
	m[0][0], m[1][1], m[2][2], m[3][3] = 1, 1, 1, 1
	return m
}

func Translate(x, y, z float64) Mat4 {
	m := Identity()
	m[0][3], m[1][3], m[2][3] = x, y, z
	return m
}

func Scale(x, y, z float64) Mat4 {
	m := Identity()
	m[0][0], m[1][1], m[2][2] = x, y, z
	return m
}

func RotateX(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[1][1], m[1][2] = c, -s
	m[2][1], m[2][2] = s, c
	return m
}

func RotateY(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][2] = c, s
	m[2][0], m[2][2] = -s, c
	return m
}

func RotateZ(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][1] = c, -s
	m[1][0], m[1][1] = s, c
	return m
}

// Mul returns m * n (apply n first, then m).
func (m Mat4) Mul(n Mat4) Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			var s float64
			for k := 0; k < 4; k++ {
				s += m[r][k] * n[k][c]
			}
			out[r][c] = s
		}
	}
	return out
}

func (m Mat4) Transpose() Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = m[c][r]
		}
	}
	return out
}

// TransformPoint applies the affine matrix to a point (w = 1).
func (m Mat4) TransformPoint(p Vec3) Vec3 {
	x := m[0][0]*p.X + m[0][1]*p.Y + m[0][2]*p.Z + m[0][3]
	y := m[1][0]*p.X + m[1][1]*p.Y + m[1][2]*p.Z + m[1][3]
	z := m[2][0]*p.X + m[2][1]*p.Y + m[2][2]*p.Z + m[2][3]
	w := m[3][0]*p.X + m[3][1]*p.Y + m[3][2]*p.Z + m[3][3]
	if w != 0 && w != 1 {
		return Vec3{x / w, y / w, z / w}
	}
	return Vec3{x, y, z}
}

// TransformDir applies the linear part of the matrix to a direction (w = 0).
func (m Mat4) TransformDir(d Vec3) Vec3 {
	return Vec3{
		m[0][0]*d.X + m[0][1]*d.Y + m[0][2]*d.Z,
		m[1][0]*d.X + m[1][1]*d.Y + m[1][2]*d.Z,
		m[2][0]*d.X + m[2][1]*d.Y + m[2][2]*d.Z,
	}
}

func (m Mat4) det3() float64 {
	return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
}

// Inverse returns the inverse of an affine 4x4 matrix.
func (m Mat4) Inverse() Mat4 {
	a00, a01, a02 := m[0][0], m[0][1], m[0][2]
	a10, a11, a12 := m[1][0], m[1][1], m[1][2]
	a20, a21, a22 := m[2][0], m[2][1], m[2][2]
	det := a00*(a11*a22-a12*a21) - a01*(a10*a22-a12*a20) + a02*(a10*a21-a11*a20)
	if det == 0 {
		return Identity()
	}
	invDet := 1.0 / det
	var r Mat4
	r[0][0] = (a11*a22 - a12*a21) * invDet
	r[0][1] = (a02*a21 - a01*a22) * invDet
	r[0][2] = (a01*a12 - a02*a11) * invDet
	r[1][0] = (a12*a20 - a10*a22) * invDet
	r[1][1] = (a00*a22 - a02*a20) * invDet
	r[1][2] = (a02*a10 - a00*a12) * invDet
	r[2][0] = (a10*a21 - a11*a20) * invDet
	r[2][1] = (a01*a20 - a00*a21) * invDet
	r[2][2] = (a00*a11 - a01*a10) * invDet
	tx, ty, tz := m[0][3], m[1][3], m[2][3]
	r[0][3] = -(r[0][0]*tx + r[0][1]*ty + r[0][2]*tz)
	r[1][3] = -(r[1][0]*tx + r[1][1]*ty + r[1][2]*tz)
	r[2][3] = -(r[2][0]*tx + r[2][1]*ty + r[2][2]*tz)
	r[3][3] = 1
	return r
}

// NormalMatrix returns the upper-left 3x3 submatrix for transforming normals.
func (m Mat4) NormalMatrix() Mat3 {
	var n Mat3
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			n[r][c] = m[r][c]
		}
	}
	return n
}
''',
    "ray.go": r'''package csg3d

import "math"

// Ray is a parametric ray: P(t) = Origin + t * Dir.
type Ray struct {
	Origin Vec3
	Dir    Vec3
}

func NewRay(origin, dir Vec3) Ray { return Ray{Origin: origin, Dir: dir} }

func (r Ray) At(t float64) Vec3 { return r.Origin.Add(r.Dir.Mul(t)) }

// InvDir returns the component-wise reciprocal of the ray direction.
// Zero components map to +Inf; the slab test guards zero components explicitly.
func (r Ray) InvDir() Vec3 {
	inv := func(x float64) float64 {
		if x == 0 {
			return math.Inf(1)
		}
		return 1.0 / x
	}
	return Vec3{inv(r.Dir.X), inv(r.Dir.Y), inv(r.Dir.Z)}
}

// AABB is an axis-aligned bounding box.
type AABB struct {
	Min, Max Vec3
}

func EmptyAABB() AABB {
	inf := math.Inf(1)
	return AABB{Min: Vec3{inf, inf, inf}, Max: Vec3{-inf, -inf, -inf}}
}

func (b AABB) IsEmpty() bool {
	return b.Min.X > b.Max.X || b.Min.Y > b.Max.Y || b.Min.Z > b.Max.Z
}

func (b AABB) Union(o AABB) AABB {
	if b.IsEmpty() {
		return o
	}
	if o.IsEmpty() {
		return b
	}
	return AABB{Min: b.Min.Min(o.Min), Max: b.Max.Max(o.Max)}
}

func (b AABB) Center() Vec3 { return b.Min.Add(b.Max).Mul(0.5) }
func (b AABB) Extent() Vec3 { return b.Max.Sub(b.Min) }

func (b AABB) SurfaceArea() float64 {
	e := b.Extent()
	if e.X <= 0 || e.Y <= 0 || e.Z <= 0 {
		return 0
	}
	return 2 * (e.X*e.Y + e.Y*e.Z + e.Z*e.X)
}

// Intersect performs a slab test.
func (b AABB) Intersect(ray Ray, invDir Vec3, tMin, tMax float64) (float64, float64, bool) {
	for axis := 0; axis < 3; axis++ {
		o := ray.Origin.Comp(axis)
		inv := invDir.Comp(axis)
		t0 := (b.Min.Comp(axis) - o) * inv
		t1 := (b.Max.Comp(axis) - o) * inv
		if t0 > tMin {
			tMin = t0
		}
		if t1 < tMax {
			tMax = t1
		}
		if tMin > tMax {
			return 0, 0, false
		}
	}
	return tMin, tMax, true
}

// IntersectRay computes the reciprocal direction and performs the slab test.
func (b AABB) IntersectRay(ray Ray, tMin, tMax float64) (float64, float64, bool) {
	return b.Intersect(ray, ray.InvDir(), tMin, tMax)
}
''',
    "csg.go": r'''package csg3d

import "math"

// PrimKind enumerates analytic primitive types.
type PrimKind int

const (
	PrimSphere PrimKind = iota
	PrimBox
	PrimCylinder
)

// Primitive is an analytic convex solid in local space transformed into world space.
// Local shapes:
//   - PrimSphere:   |p| <= Radius
//   - PrimBox:      |p.x| <= Half.X, |p.y| <= Half.Y, |p.z| <= Half.Z
//   - PrimCylinder: x^2 + z^2 <= Radius^2 and |y| <= HalfHeight (capped, axis along Y)
type Primitive struct {
	Kind         PrimKind
	Material     *Material
	Transform    Mat4
	InvTransform Mat4
	NormalMat    Mat3
	Radius       float64
	Half         Vec3
	HalfHeight   float64
	Bounds       AABB
}

func newPrimitive(kind PrimKind, m Mat4, mat *Material, localMin, localMax Vec3) *Primitive {
	p := &Primitive{
		Kind:         kind,
		Material:     mat,
		Transform:    m,
		InvTransform: m.Inverse(),
		NormalMat:    m.NormalMatrix(),
	}
	// world-space bounds from the 8 transformed local corners
	b := EmptyAABB()
	for i := 0; i < 8; i++ {
		x := localMin.X
		if i&1 != 0 {
			x = localMax.X
		}
		y := localMin.Y
		if i&2 != 0 {
			y = localMax.Y
		}
		z := localMin.Z
		if i&4 != 0 {
			z = localMax.Z
		}
		w := m.TransformPoint(V(x, y, z))
		b = b.Union(AABB{Min: w, Max: w})
	}
	p.Bounds = b
	return p
}

func NewSphere(radius float64, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: V(-radius, -radius, -radius), Max: V(radius, radius, radius)}
	p := newPrimitive(PrimSphere, m, mat, local.Min, local.Max)
	p.Radius = radius
	return p
}

func NewBox(half Vec3, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: half.Neg(), Max: half}
	p := newPrimitive(PrimBox, m, mat, local.Min, local.Max)
	p.Half = half
	return p
}

func NewCylinder(radius, halfHeight float64, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: V(-radius, -halfHeight, -radius), Max: V(radius, halfHeight, radius)}
	p := newPrimitive(PrimCylinder, m, mat, local.Min, local.Max)
	p.Radius = radius
	p.HalfHeight = halfHeight
	return p
}

// localInterval returns the interval [t0, t1] where the local ray is inside the
// primitive. It works for any ray origin (inside or outside) and keeps negative
// roots so CSG interval algebra remains exact.
func (p *Primitive) localInterval(o, d Vec3) (float64, float64, bool) {
	switch p.Kind {
	case PrimSphere:
		a := d.Dot(d)
		if a < 1e-18 {
			return 0, 0, false
		}
		b := 2 * o.Dot(d)
		c := o.Dot(o) - p.Radius*p.Radius
		disc := b*b - 4*a*c
		if disc < 0 {
			return 0, 0, false
		}
		sq := math.Sqrt(disc)
		t0 := (-b - sq) / (2 * a)
		t1 := (-b + sq) / (2 * a)
		if t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	case PrimBox:
		t0 := math.Inf(-1)
		t1 := math.Inf(1)
		for axis := 0; axis < 3; axis++ {
			oa := o.Comp(axis)
			da := d.Comp(axis)
			h := p.Half.Comp(axis)
			if math.Abs(da) < 1e-15 {
				if oa < -h || oa > h {
					return 0, 0, false
				}
				continue
			}
			ta := (-h - oa) / da
			tb := (h - oa) / da
			if ta > tb {
				ta, tb = tb, ta
			}
			if ta > t0 {
				t0 = ta
			}
			if tb < t1 {
				t1 = tb
			}
			if t0 >= t1 {
				return 0, 0, false
			}
		}
		if !isFinite(t0) || !isFinite(t1) || t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	case PrimCylinder:
		r := p.Radius
		h := p.HalfHeight
		// radial constraint: x^2 + z^2 <= r^2
		a := d.X*d.X + d.Z*d.Z
		b := 2 * (o.X*d.X + o.Z*d.Z)
		c := o.X*o.X + o.Z*o.Z - r*r
		r0, r1 := math.Inf(-1), math.Inf(1)
		if a < 1e-15 {
			if c > 0 {
				return 0, 0, false
			}
		} else {
			disc := b*b - 4*a*c
			if disc < 0 {
				return 0, 0, false
			}
			sq := math.Sqrt(disc)
			r0 = (-b - sq) / (2 * a)
			r1 = (-b + sq) / (2 * a)
		}
		// vertical constraint: |y| <= h
		y0, y1 := math.Inf(-1), math.Inf(1)
		if math.Abs(d.Y) < 1e-15 {
			if o.Y < -h || o.Y > h {
				return 0, 0, false
			}
		} else {
			ta := (-h - o.Y) / d.Y
			tb := (h - o.Y) / d.Y
			if ta > tb {
				ta, tb = tb, ta
			}
			y0, y1 = ta, tb
		}
		t0 := math.Max(r0, y0)
		t1 := math.Min(r1, y1)
		if !isFinite(t0) || !isFinite(t1) || t0 >= t1 || t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	}
	return 0, 0, false
}

func isFinite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// localNormal returns the outward unit normal of the primitive at local point pt.
func (p *Primitive) localNormal(pt Vec3) Vec3 {
	switch p.Kind {
	case PrimSphere:
		if p.Radius == 0 {
			return V(0, 1, 0)
		}
		return pt.Div(p.Radius).Normalize()
	case PrimBox:
		best := 0
		bestDiff := math.Inf(1)
		for axis := 0; axis < 3; axis++ {
			diff := math.Abs(math.Abs(pt.Comp(axis)) - p.Half.Comp(axis))
			if diff < bestDiff {
				bestDiff = diff
				best = axis
			}
		}
		var n Vec3
		sign := 1.0
		if pt.Comp(best) < 0 {
			sign = -1.0
		}
		switch best {
		case 0:
			n.X = sign
		case 1:
			n.Y = sign
		default:
			n.Z = sign
		}
		return n
	case PrimCylinder:
		if math.Abs(pt.Y) >= p.HalfHeight-1e-7 {
			if pt.Y >= 0 {
				return V(0, 1, 0)
			}
			return V(0, -1, 0)
		}
		return V(pt.X, 0, pt.Z).Normalize()
	}
	return V(0, 1, 0)
}

// BoundaryHit records the surface properties at an interval endpoint.
type BoundaryHit struct {
	Point    Vec3
	Normal   Vec3
	Material *Material
}

// Span is a solid interval [Start, End] along a ray with the boundary hits at
// each endpoint. Normals always point out of the solid.
type Span struct {
	Start, End float64
	StartHit   BoundaryHit
	EndHit     BoundaryHit
}

// span computes the world-space solid interval of the primitive along ray.
func (p *Primitive) span(ray Ray) (Span, bool) {
	lo := p.InvTransform.TransformPoint(ray.Origin)
	ld := p.InvTransform.TransformDir(ray.Dir)
	t0, t1, ok := p.localInterval(lo, ld)
	if !ok {
		return Span{}, false
	}
	p0 := lo.Add(ld.Mul(t0))
	p1 := lo.Add(ld.Mul(t1))
	n0 := p.NormalMat.MulVec(p.localNormal(p0)).Normalize()
	n1 := p.NormalMat.MulVec(p.localNormal(p1)).Normalize()
	return Span{
		Start: t0,
		End:   t1,
		StartHit: BoundaryHit{
			Point:    ray.At(t0),
			Normal:   n0,
			Material: p.Material,
		},
		EndHit: BoundaryHit{
			Point:    ray.At(t1),
			Normal:   n1,
			Material: p.Material,
		},
	}, true
}

// Hit is a ray/CSG surface intersection.
type Hit struct {
	T        float64
	Point    Vec3
	Normal   Vec3 // outward unit normal of the solid
	Material *Material
	Inside   bool // true when the ray is leaving the solid (origin was inside)
}

// IntersectPrimitive intersects a ray with a single primitive, returning the
// first hit with T in [tMin, tMax). It is the brute-force reference for BVH tests.
func IntersectPrimitive(p *Primitive, ray Ray, tMin, tMax float64) (Hit, bool) {
	sp, ok := p.span(ray)
	if !ok {
		return Hit{}, false
	}
	if sp.Start >= tMin && sp.Start < tMax {
		return Hit{T: sp.Start, Point: sp.StartHit.Point, Normal: sp.StartHit.Normal, Material: sp.StartHit.Material, Inside: false}, true
	}
	if sp.Start < tMin && sp.End > tMin && sp.End < tMax {
		return Hit{T: sp.End, Point: sp.EndHit.Point, Normal: sp.EndHit.Normal, Material: sp.EndHit.Material, Inside: true}, true
	}
	return Hit{}, false
}

// CSGOp enumerates CSG tree operations.
type CSGOp int

const (
	OpLeaf CSGOp = iota
	OpUnion
	OpIntersection
	OpDifference
)

// CSGNode is a node in a CSG tree.
type CSGNode struct {
	Op          CSGOp
	Prim        *Primitive
	Left, Right *CSGNode
	Bounds      AABB
}

func Leaf(p *Primitive) *CSGNode {
	return &CSGNode{Op: OpLeaf, Prim: p, Bounds: p.Bounds}
}

func Union(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpUnion, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

func Intersection(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpIntersection, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

func Difference(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpDifference, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

// Spans is a placeholder for interval-set evaluation.
func (n *CSGNode) Spans(ray Ray) []Span {
	if n == nil {
		return nil
	}
	switch n.Op {
	case OpLeaf:
		if n.Prim == nil {
			return nil
		}
		if sp, ok := n.Prim.span(ray); ok {
			return []Span{sp}
		}
		return nil
	case OpUnion, OpIntersection:
		return append(n.Left.Spans(ray), n.Right.Spans(ray)...)
	case OpDifference:
		return n.Left.Spans(ray)
	}
	return nil
}

// TraceCSG returns the first surface hit along ray in [tMin, tMax).
func TraceCSG(node *CSGNode, ray Ray, tMin, tMax float64) (Hit, bool) {
	return traceNode(node, ray, tMin, tMax)
}

func traceNode(n *CSGNode, ray Ray, tMin, tMax float64) (Hit, bool) {
	if n == nil {
		return Hit{}, false
	}
	switch n.Op {
	case OpLeaf:
		if n.Prim == nil {
			return Hit{}, false
		}
		return IntersectPrimitive(n.Prim, ray, tMin, tMax)
	case OpUnion:
		hl, okl := traceNode(n.Left, ray, tMin, tMax)
		hr, okr := traceNode(n.Right, ray, tMin, tMax)
		if okl && okr {
			if hl.T <= hr.T {
				return hl, true
			}
			return hr, true
		}
		if okl {
			return hl, true
		}
		if okr {
			return hr, true
		}
		return Hit{}, false
	case OpIntersection:
		hl, okl := traceNode(n.Left, ray, tMin, tMax)
		hr, okr := traceNode(n.Right, ray, tMin, tMax)
		if okl && okr {
			if hl.T <= hr.T {
				return hl, true
			}
			return hr, true
		}
		return Hit{}, false
	case OpDifference:
		hl, okl := traceNode(n.Left, ray, tMin, tMax)
		if !okl {
			return Hit{}, false
		}
		hr, okr := traceNode(n.Right, ray, tMin, tMax)
		if okr && hr.T < hl.T {
			return Hit{}, false
		}
		return hl, true
	}
	return Hit{}, false
}
''',
    "bvh.go": r'''package csg3d

import "math"

// BVHNode is one node of a binary bounding volume hierarchy.
type BVHNode struct {
	Bounds       AABB
	Left, Right  int
	Start, Count int
}

// BVH is a bounding volume hierarchy over primitives.
type BVH struct {
	Nodes []BVHNode
	Prims []*Primitive
}

// BuildBVH indexes prims.
func BuildBVH(prims []*Primitive) *BVH {
	b := &BVH{Prims: append([]*Primitive(nil), prims...)}
	for i, p := range b.Prims {
		b.Nodes = append(b.Nodes, BVHNode{Bounds: p.Bounds, Left: -1, Right: -1, Start: i, Count: 1})
	}
	return b
}

// Len returns the number of BVH nodes.
func (b *BVH) Len() int { return len(b.Nodes) }

// PrimitiveCount returns the number of primitives indexed by the BVH.
func (b *BVH) PrimitiveCount() int { return len(b.Prims) }

// Intersect returns the nearest primitive hit along ray in [tMin, tMax).
func (b *BVH) Intersect(ray Ray, tMin, tMax float64) (Hit, bool) {
	h, ok, _ := b.IntersectWithStats(ray, tMin, tMax)
	return h, ok
}

// IntersectWithStats returns the nearest hit and the number of nodes visited.
func (b *BVH) IntersectWithStats(ray Ray, tMin, tMax float64) (Hit, bool, int) {
	invDir := ray.InvDir()
	bestT := tMax
	var best Hit
	found := false
	visits := 0
	for i := range b.Nodes {
		node := &b.Nodes[i]
		visits++
		if _, _, ok := node.Bounds.Intersect(ray, invDir, tMin, bestT); !ok {
			continue
		}
		if hit, ok := IntersectPrimitive(b.Prims[node.Start], ray, tMin, bestT); ok {
			if !found || hit.T < bestT {
				best = hit
				bestT = hit.T
				found = true
			}
		}
	}
	return best, found, visits
}

var _ = math.Inf
''',
    "material.go": r'''package csg3d

import "math"

// Material describes a physically based surface.
type Material struct {
	Albedo       Vec3
	Emission     Vec3
	Metallic     float64 // 0 = dielectric, 1 = metal
	Roughness    float64 // 0..1 (informational for the ray tracer)
	IOR          float64 // index of refraction (used when Transmission > 0)
	Transmission float64 // 0 = opaque, 1 = clear glass
	Absorption   Vec3    // Beer-Lambert absorption coefficient per unit length
}

func DiffuseMat(albedo Vec3) *Material {
	return &Material{Albedo: albedo, IOR: 1.0}
}

func MetalMat(albedo Vec3, roughness float64) *Material {
	return &Material{Albedo: albedo, Metallic: 1.0, Roughness: roughness, IOR: 1.0}
}

func GlassMat(ior float64, absorption Vec3) *Material {
	if ior <= 0 {
		ior = 1.5
	}
	return &Material{Albedo: V(1, 1, 1), IOR: ior, Transmission: 1.0, Absorption: absorption}
}

// FresnelSchlickCos evaluates scalar Schlick Fresnel reflectance.
func FresnelSchlickCos(cosTheta, F0 float64) float64 {
	if cosTheta < 0 {
		cosTheta = 0
	}
	if cosTheta > 1 {
		cosTheta = 1
	}
	m := 1.0 - cosTheta
	return F0 + (1.0-F0)*m*m
}

// FresnelSchlick evaluates Schlick Fresnel reflectance component-wise.
func FresnelSchlick(cosTheta float64, F0 Vec3) Vec3 {
	return Vec3{
		FresnelSchlickCos(cosTheta, F0.X),
		FresnelSchlickCos(cosTheta, F0.Y),
		FresnelSchlickCos(cosTheta, F0.Z),
	}
}

// FresnelF0 returns the normal-incidence reflectance for a material:
//   - metallic surfaces use their albedo,
//   - glass (Transmission > 0) uses ((IOR-1)/(IOR+1))^2,
//   - opaque dielectrics use 0.04.
func FresnelF0(m *Material) Vec3 {
	if m == nil {
		return V(0.04, 0.04, 0.04)
	}
	if m.Metallic >= 1.0 {
		return m.Albedo
	}
	if m.Transmission > 0 {
		n := m.IOR
		if n <= 0 {
			n = 1.5
		}
		r := (n - 1.0) / (n + 1.0)
		f0 := r * r
		return V(f0, f0, f0)
	}
	return V(0.04, 0.04, 0.04)
}

// ReflectDir reflects incident direction I about unit normal N (I points toward the surface).
func ReflectDir(I, N Vec3) Vec3 {
	return I.Sub(N.Mul(2.0 * I.Dot(N)))
}

// Refract computes the unit transmitted direction using Snell's law.
//
// I is the unit incident direction pointing toward the surface; N is the unit
// normal facing against I (dot(I, N) < 0; if N is given facing the same way it
// is flipped first). eta is n1 / n2 (incident IOR over transmitted IOR).
// Returns (T, true) on success, or (Vec3{}, false) on total internal reflection.
func Refract(I, N Vec3, eta float64) (Vec3, bool) {
	I = I.Normalize()
	N = N.Normalize()
	cosI := -I.Dot(N)
	sin2T := eta * eta * (1.0 - cosI*cosI)
	cosT := math.Sqrt(1.0 - sin2T)
	T := I.Mul(eta).Add(N.Mul(eta*cosI - cosT))
	return T.Normalize(), true
}

// BeerLambert returns exp(-absorption * distance) component-wise.
func BeerLambert(absorption Vec3, distance float64) Vec3 {
	if distance <= 0 {
		return V(1, 1, 1)
	}
	return Vec3{
		math.Exp(absorption.X * distance),
		math.Exp(absorption.Y * distance),
		math.Exp(absorption.Z * distance),
	}
}
''',
    "renderer.go": r'''package csg3d

import (
	"bytes"
	"fmt"
	"math"
	"os"
)

// Light is a point light.
type Light struct {
	Position  Vec3
	Color     Vec3
	Intensity float64
}

// Scene is a CSG root with lighting and environment settings.
type Scene struct {
	Root       *CSGNode
	Background Vec3
	Lights     []Light
	Ambient    Vec3
}

// Camera is a pinhole perspective camera.
type Camera struct {
	Position Vec3
	Target   Vec3
	Up       Vec3
	FOVY     float64 // vertical field of view in degrees
	Width    int
	Height   int
}

// Renderer holds global ray tracing parameters.
type Renderer struct {
	MaxDepth    int     // maximum reflection / refraction bounces
	Eps         float64 // ray and shadow bias epsilon
	Exposure    float64 // linear exposure applied before tone mapping
	MaxDistance float64 // maximum primary/secondary ray distance
}

func DefaultRenderer(maxDepth int) *Renderer {
	return &Renderer{MaxDepth: maxDepth, Eps: 1e-4, Exposure: 1.0, MaxDistance: 1e6}
}

// Image is a linear RGB image stored row-major from the top-left.
type Image struct {
	Width, Height int
	Pix           []Vec3
}

func (im *Image) At(x, y int) Vec3 {
	return im.Pix[y*im.Width+x]
}

// InShadow tests whether the point p (with surface normal n) is occluded from
// lightPos by the scene. The origin is offset along the normal by the renderer
// epsilon to avoid self-intersection (shadow acne) while remaining small enough
// not to detach contact shadows (peter-panning).
func (rd *Renderer) InShadow(scene *Scene, p, n, lightPos Vec3) bool {
	if scene == nil || scene.Root == nil {
		return false
	}
	toLight := lightPos.Sub(p)
	dist := toLight.Length()
	if dist < 1e-9 {
		return false
	}
	Ldir := toLight.Div(dist)
	_, hit := TraceCSG(scene.Root, Ray{Origin: p, Dir: Ldir}, 0, dist)
	return hit
}

func (rd *Renderer) radiance(scene *Scene, ray Ray, depth int) Vec3 {
	hit, ok := TraceCSG(scene.Root, ray, rd.Eps, rd.MaxDistance)
	if !ok {
		return scene.Background
	}
	return rd.shadeHit(scene, ray, hit, depth)
}

func (rd *Renderer) shadeHit(scene *Scene, ray Ray, hit Hit, depth int) Vec3 {
	m := hit.Material
	if m == nil {
		m = &Material{Albedo: V(0.5, 0.5, 0.5), IOR: 1.5}
	}
	if m.Emission.LengthSq() > 0 {
		return m.Emission
	}

	I := ray.Dir.Normalize()
	Ng := hit.Normal.Normalize()
	frontFace := I.Dot(Ng) < 0
	N := Ng
	if !frontFace {
		N = Ng.Neg()
	}
	cosI := -I.Dot(N)
	if cosI < 0 {
		cosI = 0
	}
	F := FresnelSchlick(cosI, FresnelF0(m))
	oneMinusF := V(1, 1, 1).Sub(F)

	if m.Transmission > 0 && depth < rd.MaxDepth {
		ior := m.IOR
		if ior <= 0 {
			ior = 1.5
		}
		Rdir := ReflectDir(I, N).Normalize()
		refl := rd.radiance(scene, Ray{Origin: hit.Point.Add(N.Mul(rd.Eps)), Dir: Rdir}, depth+1)
		eta := 1.0 / ior
		tDir, ok := Refract(I, N, eta)
		if !ok {
			return refl
		}
		refr := rd.radiance(scene, Ray{Origin: hit.Point.Sub(N.Mul(rd.Eps)), Dir: tDir}, depth+1)
		return refl.Add(refr)
	}

	if m.Transmission > 0 {
		// Depth limit reached inside a transmissive material: no further transport.
		return Vec3{}
	}

	out := m.Emission
	kD := oneMinusF.Mul(1.0 - m.Metallic)

	for _, l := range scene.Lights {
		toLight := l.Position.Sub(hit.Point)
		dist := toLight.Length()
		if dist < 1e-9 {
			continue
		}
		Ldir := toLight.Div(dist)
		nDotL := N.Dot(Ldir)
		if nDotL <= 0 {
			continue
		}
		if rd.InShadow(scene, hit.Point, N, l.Position) {
			continue
		}
		atten := 1.0 / (1.0 + 0.015*dist*dist)
		rad := l.Color.Mul(l.Intensity * atten * nDotL)
		diffuse := m.Albedo.MulV(kD).Mul(1.0 / math.Pi)
		out = out.Add(diffuse.MulV(rad))
	}

	if scene.Ambient.LengthSq() > 0 {
		out = out.Add(m.Albedo.MulV(kD).MulV(scene.Ambient))
	}

	if depth < rd.MaxDepth {
		Rdir := ReflectDir(I, N).Normalize()
		refl := rd.radiance(scene, Ray{Origin: hit.Point.Add(N.Mul(rd.Eps)), Dir: Rdir}, depth+1)
		out = out.Add(refl.MulV(F))
	}
	return out
}

// ToneMap applies a per-channel Reinhard tone map after clamping negatives.
func ToneMap(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		return x / (1.0 + x)
	}
	return V(f(c.X), f(c.Y), f(c.Z))
}

// LinearToSRGB converts a linear [0,1] color to sRGB.
func LinearToSRGB(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 1
		}
		if x <= 0.0031308 {
			return 12.92 * x
		}
		return 1.055*math.Pow(x, 1.0/2.4) - 0.055
	}
	return V(f(c.X), f(c.Y), f(c.Z))
}

// Render renders the scene from cam into a linear RGB image of width x height.
func (rd *Renderer) Render(scene *Scene, cam Camera, width, height int) *Image {
	img := &Image{Width: width, Height: height, Pix: make([]Vec3, width*height)}
	forward := cam.Target.Sub(cam.Position).Normalize()
	right := forward.Cross(cam.Up).Normalize()
	trueUp := right.Cross(forward)
	aspect := float64(width) / float64(height)
	tanHalf := math.Tan(cam.FOVY * math.Pi / 360.0)
	exposure := rd.Exposure
	if exposure <= 0 {
		exposure = 1.0
	}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			ndcX := (2.0*(float64(x)+0.5)/float64(width) - 1.0) * aspect * tanHalf
			ndcY := (1.0 - 2.0*(float64(y)+0.5)/float64(height)) * tanHalf
			dir := forward.Add(right.Mul(ndcX)).Add(trueUp.Mul(ndcY)).Normalize()
			col := rd.radiance(scene, Ray{Origin: cam.Position, Dir: dir}, 0)
			img.Pix[y*width+x] = col.Mul(exposure)
		}
	}
	return img
}

// EncodePPM encodes the image as binary PPM (P6), applying Reinhard tone mapping
// and the sRGB transfer curve.
func (im *Image) EncodePPM() []byte {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "P6\n%d %d\n255\n", im.Width, im.Height)
	out := make([]byte, 0, len(im.Pix)*3)
	toByte := func(x float64) byte {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 255
		}
		return byte(x*255.0 + 0.5)
	}
	for _, p := range im.Pix {
		s := LinearToSRGB(ToneMap(p))
		out = append(out, toByte(s.X), toByte(s.Y), toByte(s.Z))
	}
	buf.Write(out)
	return buf.Bytes()
}

// WritePPM writes a binary PPM file.
func WritePPM(path string, im *Image) error {
	return os.WriteFile(path, im.EncodePPM(), 0o644)
}

// CanonicalScene is the fixed reference scene used for the rendered-image check:
// a hollow glass sphere shell, a scaled rotated box, a metallic sphere and a
// ground plane with two point lights.
func CanonicalScene() *Scene {
	groundMat := &Material{Albedo: V(0.50, 0.52, 0.57), Roughness: 0.9, IOR: 1.0}
	ground := NewBox(V(10, 0.05, 10), Translate(0, -0.05, 0), groundMat)

	glassMat := GlassMat(1.5, V(0.08, 0.03, 0.02))
	outer := NewSphere(1.0, Translate(-0.9, 1.0, 0.2), glassMat)
	inner := NewSphere(0.85, Translate(-0.9, 1.0, 0.2), glassMat)
	glassShell := Difference(Leaf(outer), Leaf(inner))

	boxMat := &Material{Albedo: V(0.85, 0.28, 0.18), Roughness: 0.5, IOR: 1.0}
	boxM := Translate(1.5, 0.52, -0.4).Mul(RotateY(0.6)).Mul(RotateX(0.22)).Mul(Scale(1.15, 0.8, 0.9))
	box := NewBox(V(0.5, 0.5, 0.5), boxM, boxMat)

	metalMat := MetalMat(V(0.85, 0.78, 0.65), 0.15)
	ball := NewSphere(0.48, Translate(0.45, 0.48, 1.25), metalMat)

	root := Union(Union(Leaf(ground), glassShell), Union(Leaf(box), Leaf(ball)))
	return &Scene{
		Root:       root,
		Background: V(0.07, 0.09, 0.14),
		Lights: []Light{
			{Position: V(4.5, 6.5, 3.5), Color: V(1.0, 0.97, 0.92), Intensity: 12.0},
			{Position: V(-5.0, 3.0, -2.0), Color: V(0.55, 0.65, 0.85), Intensity: 3.5},
		},
		Ambient: V(0.03, 0.035, 0.045),
	}
}

// CanonicalCamera is the fixed reference camera for the rendered-image check.
func CanonicalCamera() Camera {
	return Camera{
		Position: V(3.4, 2.5, 4.9),
		Target:   V(-0.1, 0.95, 0.1),
		Up:       V(0, 1, 0),
		FOVY:     38,
	}
}

// RenderCanonical renders CanonicalScene() from CanonicalCamera().
func RenderCanonical(width, height, maxDepth int) *Image {
	rd := DefaultRenderer(maxDepth)
	return rd.Render(CanonicalScene(), CanonicalCamera(), width, height)
}
''',
    "mesh.go": r'''package csg3d

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
)

// SDF returns the signed distance to the CSG solid (negative inside, positive
// outside). It is exact for rigid transforms and uniform scales; for
// non-uniform scales the local distance is rescaled by the cube root of the
// linear determinant, which is a standard approximation.
func (n *CSGNode) SDF(p Vec3) float64 {
	if n == nil {
		return 1
	}
	switch n.Op {
	case OpLeaf:
		if n.Prim == nil {
			return 1
		}
		l := n.Prim.InvTransform.TransformPoint(p)
		return n.Prim.localSDF(l) * n.Prim.sdfScale()
	case OpUnion:
		return math.Min(n.Left.SDF(p), n.Right.SDF(p))
	case OpIntersection:
		return math.Max(n.Left.SDF(p), n.Right.SDF(p))
	case OpDifference:
		return math.Max(n.Left.SDF(p), -n.Right.SDF(p))
	}
	return 1
}

func (p *Primitive) localSDF(l Vec3) float64 {
	switch p.Kind {
	case PrimSphere:
		return l.Length() - p.Radius
	case PrimBox:
		q := Vec3{math.Abs(l.X) - p.Half.X, math.Abs(l.Y) - p.Half.Y, math.Abs(l.Z) - p.Half.Z}
		outside := V(math.Max(q.X, 0), math.Max(q.Y, 0), math.Max(q.Z, 0)).Length()
		inside := math.Min(math.Max(q.X, math.Max(q.Y, q.Z)), 0)
		return outside + inside
	case PrimCylinder:
		dr := math.Hypot(l.X, l.Z) - p.Radius
		dy := math.Abs(l.Y) - p.HalfHeight
		outside := math.Hypot(math.Max(dr, 0), math.Max(dy, 0))
		inside := math.Min(math.Max(dr, dy), 0)
		return outside + inside
	}
	return 0
}

func (p *Primitive) sdfScale() float64 {
	s := math.Cbrt(math.Abs(p.Transform.det3()))
	if s < 1e-12 {
		return 1
	}
	return s
}

// Mesh is an indexed triangle mesh.
type Mesh struct {
	Vertices  []Vec3
	Triangles [][3]int
}

// SignedVolume returns the signed volume enclosed by the mesh
// (sum of a . (b x c) / 6 over all triangles). Positive for outward winding.
func (m *Mesh) SignedVolume() float64 {
	var v float64
	for _, tri := range m.Triangles {
		a := m.Vertices[tri[0]]
		b := m.Vertices[tri[1]]
		c := m.Vertices[tri[2]]
		v += a.Dot(b.Cross(c)) / 6.0
	}
	return v
}

// IsWatertight reports whether the mesh is a closed, consistently oriented
// manifold: every directed half-edge appears exactly once and its reverse
// appears exactly once (so every undirected edge has exactly two opposite
// half-edges), with no degenerate vertex-index triangles.
func (m *Mesh) IsWatertight() bool {
	if len(m.Triangles) == 0 {
		return false
	}
	type edge struct{ a, b int }
	directed := make(map[edge]int, len(m.Triangles)*3)
	for _, tri := range m.Triangles {
		if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
			return false
		}
		for i := 0; i < 3; i++ {
			a, b := tri[i], tri[(i+1)%3]
			if a < 0 || a >= len(m.Vertices) || b < 0 || b >= len(m.Vertices) {
				return false
			}
			directed[edge{a, b}]++
		}
	}
	for e, cnt := range directed {
		if cnt != 1 || directed[edge{e.b, e.a}] != 1 {
			return false
		}
	}
	return true
}

// EulerCharacteristic returns V - E + F over the referenced vertices, undirected
// edges and triangles of the mesh.
func (m *Mesh) EulerCharacteristic() int {
	verts := make(map[int]struct{}, len(m.Vertices))
	edges := make(map[[2]int]struct{}, len(m.Triangles)*3/2)
	for _, tri := range m.Triangles {
		for i := 0; i < 3; i++ {
			a, b := tri[i], tri[(i+1)%3]
			verts[a] = struct{}{}
			verts[b] = struct{}{}
			if a > b {
				a, b = b, a
			}
			edges[[2]int{a, b}] = struct{}{}
		}
	}
	return len(verts) - len(edges) + len(m.Triangles)
}

// SDFMesh polygonizes the CSG solid's zero level set inside bounds using
// marching tetrahedra on a (res+1)^3 grid.
func SDFMesh(node *CSGNode, bounds AABB, res int) *Mesh {
	if res < 2 {
		res = 2
	}
	n := res + 1
	vals := make([]float64, n*n*n)
	pos := func(i, j, k int) Vec3 {
		return Vec3{
			bounds.Min.X + (bounds.Max.X-bounds.Min.X)*float64(i)/float64(res),
			bounds.Min.Y + (bounds.Max.Y-bounds.Min.Y)*float64(j)/float64(res),
			bounds.Min.Z + (bounds.Max.Z-bounds.Min.Z)*float64(k)/float64(res),
		}
	}
	gridIndex := func(i, j, k int) int { return (k*n+j)*n + i }
	for k := 0; k < n; k++ {
		for j := 0; j < n; j++ {
			for i := 0; i < n; i++ {
				v := node.SDF(pos(i, j, k))
				if math.Abs(v) < 1e-9 {
					v = 1e-9
				}
				vals[gridIndex(i, j, k)] = v
			}
		}
	}

	mesh := &Mesh{}
	getVertex := func(ga, gb int) int {
		ai, aj, ak := ga%n, (ga/n)%n, ga/(n*n)
		bi, bj, bk := gb%n, (gb/n)%n, gb/(n*n)
		pa, pb := pos(ai, aj, ak), pos(bi, bj, bk)
		va, vb := vals[ga], vals[gb]
		t := va / (va - vb)
		p := pa.Add(pb.Sub(pa).Mul(t))
		idx := len(mesh.Vertices)
		mesh.Vertices = append(mesh.Vertices, p)
		return idx
	}
	addTri := func(a, b, c int) {
		if a == b || b == c || a == c {
			return
		}
		mesh.Triangles = append(mesh.Triangles, [3]int{a, b, c})
	}

	corners := [8][3]int{
		{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
		{0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
	}
	// Kuhn subdivision of a cube into 6 tetrahedra sharing diagonal 0-7.
	tets := [6][4]int{
		{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
		{0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7},
	}

	for k := 0; k < res; k++ {
		for j := 0; j < res; j++ {
			for i := 0; i < res; i++ {
				var g [8]int
				for c := 0; c < 8; c++ {
					g[c] = gridIndex(i+corners[c][0], j+corners[c][1], k+corners[c][2])
				}
				for _, tet := range tets {
					var inside [4]int
					var outside [4]int
					ni, no := 0, 0
					for _, ci := range tet {
						if vals[g[ci]] < 0 {
							inside[ni] = ci
							ni++
						} else {
							outside[no] = ci
							no++
						}
					}
					switch ni {
					case 1:
						a := inside[0]
						b, c, d := outside[0], outside[1], outside[2]
						addTri(getVertex(g[a], g[b]), getVertex(g[a], g[c]), getVertex(g[a], g[d]))
					case 3:
						d := outside[0]
						a, b, c := inside[0], inside[1], inside[2]
						addTri(getVertex(g[d], g[a]), getVertex(g[d], g[b]), getVertex(g[d], g[c]))
					case 2:
						a, b := inside[0], inside[1]
						c, d := outside[0], outside[1]
						vAC := getVertex(g[a], g[c])
						vAD := getVertex(g[a], g[d])
						vBD := getVertex(g[b], g[d])
						vBC := getVertex(g[b], g[c])
						addTri(vAC, vAD, vBD)
						addTri(vAC, vBD, vBC)
					}
				}
			}
		}
	}

	return mesh
}

// EncodeOBJ serializes the mesh as Wavefront OBJ text (1-based face indices).
func (m *Mesh) EncodeOBJ() []byte {
	var sb strings.Builder
	sb.WriteString("# csg3d mesh\n")
	for _, v := range m.Vertices {
		fmt.Fprintf(&sb, "v %.6f %.6f %.6f\n", v.X, v.Y, v.Z)
	}
	for _, t := range m.Triangles {
		fmt.Fprintf(&sb, "f %d %d %d\n", t[0]+1, t[1]+1, t[2]+1)
	}
	return []byte(sb.String())
}

func (m *Mesh) WriteOBJ(path string) error {
	return os.WriteFile(path, m.EncodeOBJ(), 0o644)
}

// EncodeSTL serializes the mesh as binary STL (80-byte header, uint32 count,
// 50 bytes per triangle: normal, 3 vertices, uint16 attribute byte count).
func (m *Mesh) EncodeSTL() []byte {
	buf := make([]byte, 80+4+50*len(m.Triangles))
	copy(buf[0:80], "csg3d binary STL")
	binary.LittleEndian.PutUint32(buf[80:84], uint32(len(m.Triangles)))
	off := 84
	for _, t := range m.Triangles {
		a := m.Vertices[t[0]]
		b := m.Vertices[t[1]]
		c := m.Vertices[t[2]]
		n := b.Sub(a).Cross(c.Sub(a)).Normalize()
		vals := []float64{
			n.X, n.Y, n.Z,
			a.X, a.Y, a.Z,
			b.X, b.Y, b.Z,
			c.X, c.Y, c.Z,
		}
		for _, v := range vals {
			binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(float32(v)))
			off += 4
		}
		off += 2 // attribute byte count = 0
	}
	return buf
}

func (m *Mesh) WriteSTL(path string) error {
	return os.WriteFile(path, m.EncodeSTL(), 0o644)
}
''',
    "smoke_test.go": r'''package csg3d

import (
	"math"
	"testing"
)

func TestSmokeCSGHollowShell(t *testing.T) {
	mat := DiffuseMat(V(0.8, 0.3, 0.2))
	outer := NewSphere(2.0, Identity(), mat)
	inner := NewSphere(1.0, Identity(), mat)
	shell := Difference(Leaf(outer), Leaf(inner))
	ray := Ray{Origin: V(-5, 0, 0), Dir: V(1, 0, 0)}
	want := []float64{3, 4, 6, 7}
	tmin := 0.0
	for i, w := range want {
		h, ok := TraceCSG(shell, ray, tmin, 1e9)
		if !ok {
			t.Fatalf("shell hit %d: miss (want t=%.1f)", i, w)
		}
		if math.Abs(h.T-w) > 1e-5 {
			t.Fatalf("shell hit %d: t=%.6f want %.1f", i, h.T, w)
		}
		tmin = h.T + 1e-4
	}
}

func TestSmokeBVHMatchesLinearAndIsFast(t *testing.T) {
	mat := DiffuseMat(V(0.6, 0.7, 0.8))
	prims := make([]*Primitive, 0, 64)
	for i := 0; i < 64; i++ {
		cx := float64(i%8)*2.5 - 8.75
		cy := float64((i/8)%8)*2.5 - 8.75
		prims = append(prims, NewSphere(0.7, Translate(cx, cy, 0), mat))
	}
	bvh := BuildBVH(prims)
	if bvh.Len() < 2*len(prims)-1 {
		t.Fatalf("BVH has %d nodes, expected a binary tree with >= %d", bvh.Len(), 2*len(prims)-1)
	}
	totalVisits := 0
	for i := 0; i < 40; i++ {
		ang := float64(i) * 0.37
		o := V(13*math.Cos(ang), 2.5, 13*math.Sin(ang))
		target := V(float64((i*5)%8)*2.5-8.75, float64((i*3)%8)*2.5-8.75, 0)
		ray := Ray{Origin: o, Dir: target.Sub(o).Normalize()}
		// brute force
		var want Hit
		bestT := math.Inf(1)
		wantOK := false
		for _, p := range prims {
			if h, ok := IntersectPrimitive(p, ray, 0, bestT); ok {
				want = h
				bestT = h.T
				wantOK = true
			}
		}
		got, gotOK, visits := bvh.IntersectWithStats(ray, 0, 1e9)
		totalVisits += visits
		if wantOK != gotOK {
			t.Fatalf("ray %d: hit mismatch brute=%v bvh=%v", i, wantOK, gotOK)
		}
		if wantOK && math.Abs(got.T-want.T) > 1e-6 {
			t.Fatalf("ray %d: T mismatch brute=%.6f bvh=%.6f", i, want.T, got.T)
		}
	}
	if avg := float64(totalVisits) / 40.0; avg >= float64(bvh.Len())*0.5 {
		t.Fatalf("BVH visits too many nodes on average: %.1f / %d", avg, bvh.Len())
	}
	// Axis-aligned ray must work (zero direction components).
	ray := Ray{Origin: V(-20, -8.75, 0), Dir: V(1, 0, 0)}
	if _, ok := bvh.Intersect(ray, 0, 1e9); !ok {
		t.Fatalf("axis-aligned ray through scene center should hit")
	}
}

func TestSmokeMeshClosed(t *testing.T) {
	sph := Leaf(NewSphere(0.8, Identity(), nil))
	m := SDFMesh(sph, AABB{Min: V(-1.1, -1.1, -1.1), Max: V(1.1, 1.1, 1.1)}, 14)
	if !m.IsWatertight() {
		t.Fatalf("sphere mesh is not watertight (V=%d F=%d)", len(m.Vertices), len(m.Triangles))
	}
	if chi := m.EulerCharacteristic(); chi != 2 {
		t.Fatalf("sphere mesh Euler characteristic = %d, want 2", chi)
	}
	want := 4.0 / 3.0 * math.Pi * 0.8 * 0.8 * 0.8
	vol := m.SignedVolume()
	if math.Abs(vol-want)/want > 0.08 {
		t.Fatalf("sphere mesh volume %.4f, want ~%.4f", vol, want)
	}
}

func TestSmokeOpticsAndRender(t *testing.T) {
	// Refraction bends toward the normal on entry.
	I := V(0.5, 0, -math.Sqrt(3)/2)
	T, ok := Refract(I, V(0, 0, 1), 1.0/1.5)
	if !ok || T.X >= I.X {
		t.Fatalf("entry refraction should bend toward normal: T=%v ok=%v", T, ok)
	}
	if _, ok := Refract(V(math.Sqrt(3)/2, 0, -0.5), V(0, 0, 1), 1.5); ok {
		t.Fatalf("expected total internal reflection")
	}
	if f := FresnelSchlickCos(0, 0.04); math.Abs(f-1) > 1e-9 {
		t.Fatalf("grazing Fresnel should approach 1, got %v", f)
	}
	// Canonical render is non-blank and finite.
	img := RenderCanonical(24, 18, 2)
	if len(img.Pix) != 24*18 {
		t.Fatalf("bad image size")
	}
	nonZero := 0
	for _, p := range img.Pix {
		if math.IsNaN(p.X) || math.IsNaN(p.Y) || math.IsNaN(p.Z) {
			t.Fatalf("NaN pixel in render")
		}
		if p.X+p.Y+p.Z > 0.01 {
			nonZero++
		}
	}
	if nonZero < len(img.Pix)/2 {
		t.Fatalf("render is nearly blank (%d/%d lit pixels)", nonZero, len(img.Pix))
	}
}
''',
    "ISSUE.md": r'''# voxel_csg_raytracer — make the `csg3d` library correct

This repository contains a multi-file Go 3D rendering library (`module csg3d`, stdlib only).
It is supposed to provide:

1. exact constructive-solid-geometry (CSG) ray tracing via interval Boolean algebra,
2. a surface-area-heuristic BVH that accelerates nearest-hit queries,
3. physically based ray optics (Fresnel reflection, Snell refraction, total internal
   reflection, Beer-Lambert absorption, shadow bias),
4. watertight indexed triangle meshing of a CSG solid's signed distance field with OBJ/STL
   export, and
5. deterministic PPM image rendering of a fixed canonical scene.

Several subsystems are incomplete or wrong. The visible test suite (`go test ./...`) fails,
and the hidden grader tests the contracts below directly. Keep every exported type,
function and method signature compatible. You may add unexported helpers. Do not change
`CanonicalScene`, `CanonicalCamera`, or the light/material geometry parameters; only fix
the rendering/optics/CSG/BVH/mesh implementations. Standard library only.

Run `go test -race ./...` (must pass without data races and finish quickly).

---

## 1. Vectors, matrices, primitives (`vec3.go`, `ray.go`, `csg.go`)

* `Mat4` is row-major, column-vector convention: `v' = M * v`. `M.Mul(N)` applies `N`
  first, then `M`. Transforms are affine.
* `Mat4.Inverse()` must invert affine transforms; `NormalMatrix()` must return the
  inverse-transpose of the upper-left 3×3 block (so normals stay perpendicular to surfaces
  under rotation **and non-uniform scaling**).
* `AABB.Intersect(ray, invDir, tMin, tMax)` is a slab test. It must:
  * respect the caller's initial `[tMin, tMax]`;
  * handle negative direction components (swap the two slab roots);
  * handle zero direction components without producing `NaN`: if the origin lies outside
    that slab the ray misses; if it lies inside, that slab imposes no constraint. If all
    direction components are zero and the origin is inside the box, return `(tMin, tMax,
    true)` unchanged.
  * `IntersectRay` computes `InvDir` and delegates.
* `Primitive` represents a convex analytic solid in local space, transformed to world space
  by `Transform`:
  * `PrimSphere`: `|p| <= Radius`;
  * `PrimBox`: `|p.x| <= Half.X`, `|p.y| <= Half.Y`, `|p.z| <= Half.Z`;
  * `PrimCylinder`: `x² + z² <= Radius²` and `|y| <= HalfHeight` (capped, axis along local Y).
  A world ray is mapped into local space with `InvTransform` for both origin and direction
  (do not renormalize the direction: the parameter `t` must stay identical in both spaces).
  Hit normals are computed in local space and transformed by `NormalMat` and normalized.
  Constructors must compute `InvTransform`, `NormalMat`, and world `Bounds`.
* Primitive intersections must compute the full local interval `[t_enter, t_exit]`
  (including negative roots when the origin is inside), and hit tests must work for rays
  that start inside a solid: the exit surface is reported with `Inside = true`.

### CSG semantics

`Leaf`, `Union`, `Intersection`, `Difference` build a tree (`OpLeaf`, `OpUnion`,
`OpIntersection`, `OpDifference`). Each node must evaluate exact **solid intervals** along
the ray: for every ray, a primitive yields at most one interval `[l0, l1]` where the ray
is inside it; tree nodes combine interval sets:

* Union: union of intervals.
* Intersection: intersection of intervals.
* Difference `A \ B`: intervals of `A` minus intervals of `B` (may split one interval into
  several). Every boundary introduced by `B` keeps `B`'s material but has its outward
  normal **negated**, because removing `B` exposes a surface whose outward normal points
  into the removed volume. Boundaries introduced by `A` keep `A`'s material and normal.

`TraceCSG(node, ray, tMin, tMax)` returns the first CSG surface boundary with `t` in
`[tMin, tMax)`:

* entry into the solid: `Inside = false`;
* if `tMin` lies inside a solid span, the next boundary is the exit surface with
  `Inside = true`;
* `Hit` carries `T`, world `Point`, unit outward `Normal`, `Material`, `Inside`.

This must produce correct results for hollow shells (e.g. sphere radius 2 minus concentric
sphere radius 1 has four boundaries along a diameter with alternating materials/normals),
partial differences/dents, overlapping unions, and intersections. `IntersectPrimitive`
must remain the brute-force single-primitive reference (nearest boundary in `[tMin, tMax)`).

---

## 2. BVH acceleration (`bvh.go`)

`BuildBVH(prims)` must build a genuine binary **surface-area-heuristic** BVH:

* full binary tree with one primitive per leaf, so `Len() == 2*len(prims)-1` for non-empty
  input;
* choose splits by SAH over the largest centroid extent (or better) and stop/choose splits
  by comparing leaf cost against split cost;
* traversal must cull with `AABB.Intersect` and visit the nearer child first (explicit stack
  is fine), descending only into AABBs that can still contain a closer hit;
* `Intersect(ray, tMin, tMax)` must return the exact same nearest hit as a brute-force scan
  over `IntersectPrimitive` for all rays (including axis-aligned rays whose directions have
  zero components), matching `T` (within 1e-7), `Point`, `Normal`, `Material` pointer and
  `Inside`;
* `IntersectWithStats` additionally returns the number of BVH nodes visited (a node counts
  when its AABB passes the slab test and is traversed). On a scene of 400 scattered mixed
  primitives with ~1000 rays, average visits must be **< 15% of `Len()`**; for
  axis-aligned rays on the same scene < 25%.

A linear scan over all primitives does not satisfy these tests.

---

## 3. Ray optics and shading (`material.go`, `renderer.go`)

### Analytic helpers

* `FresnelSchlickCos(cosTheta, F0) = F0 + (1-F0) * (1 - cosTheta)^5` (clamped cos to `[0,1]`).
  `FresnelSchlick` applies it component-wise.
* `FresnelF0(m)`: metallic (`Metallic >= 1`) → `Albedo`; transmissive glass
  (`Transmission > 0`) → scalar `((IOR-1)/(IOR+1))²` replicated; otherwise `(0.04, 0.04, 0.04)`.
* `ReflectDir(I, N) = I - 2*dot(I,N)*N` with `I` pointing toward the surface.
* `Refract(I, N, eta)` with `eta = n_incident / n_transmitted`:
  * normalize `I` and `N`; ensure `N` faces against `I` (`dot(I,N) < 0`), flipping `N` if
    needed;
  * Snell: `sin²θt = eta² (1 - cos²θi)`; if `sin²θt > 1` return `(Vec3{}, false)` — this is
    total internal reflection (TIR);
  * otherwise `T = normalize(eta*I + (eta*cosθi - cosθt)*N)` and return `(T, true)`.
* `BeerLambert(absorption, distance)` returns component-wise `exp(-absorption * distance)`
  (and `(1,1,1)` for `distance <= 0`).

### Renderer

`Renderer` recursively computes outgoing radiance:

* Misses return `Scene.Background`.
* Emission (`Emission != 0`) returns `Emission`.
* Orient the shading normal `N` against the incident ray (`N = -Ng` when the ray leaves the
  solid, i.e. when `hit.Inside` is true). `cosI = -dot(I, N)` and
  `F = FresnelSchlick(cosI, FresnelF0(m))`.
* **Transmissive materials** (`Transmission > 0`, while `depth < MaxDepth`):
  * reflection direction `ReflectDir(I, N)`, refracted direction `Refract(I, N, eta)` with
    `eta = 1/IOR` on entry (`!hit.Inside`) and `eta = IOR` on exit (`hit.Inside`);
  * on TIR, all energy is reflected: return the reflected radiance;
  * otherwise return `F * refl + (1-F) * refr`;
  * Beer-Lambert absorption applies to the distance traveled **inside** the glass: for the
    reflected ray when the hit is an exit hit (`Inside == true`), for the refracted ray
    when the hit is an entry hit (`Inside == false`), using the distance to the next
    surface along that ray and `m.Absorption`;
  * rays must not self-intersect: offset ray origins by `±N * Eps` on the proper side;
  * if `depth >= MaxDepth`, return zero radiance for transmissive surfaces.
* **Opaque materials**:
  * `kD = (1-F) * (1 - Metallic)`;
  * for each `Scene.Lights` (point lights): `L = normalize(light.Position - P)`, `nDotL = dot(N,L)`;
    if `nDotL <= 0` skip; if shadowed skip; attenuation `1 / (1 + 0.015 * dist²)`;
    add `Albedo * kD / π * light.Color * light.Intensity * attenuation * nDotL`;
  * ambient: add `Albedo * kD * Scene.Ambient`;
  * specular: while `depth < MaxDepth`, trace the reflected ray from `P + N*Eps` and add
    `F * radiance`.
* **Shadows / bias**: `Renderer.InShadow(scene, p, n, lightPos)` traces from
  `p + normalize(n) * Eps` toward the light in `[Eps, dist - Eps]` and returns true if any
  CSG surface lies in between. This must prevent shadow acne for points numerically on a
  surface (including points a few 1e-9 inside) without detaching contact shadows
  (peter-panning) for nearby geometry.
* Shading must never create energy (`>1` from a unit background through clear glass), leak
  NaN/Inf, or produce negative radiance.

### Tone mapping and PPM

`ToneMap(c)` clamps negative/NaN to 0 and applies per-channel Reinhard `c / (1 + c)`.
`LinearToSRGB(c)` maps to sRGB (`12.92*x` for `x <= 0.0031308`, else
`1.055*x^(1/2.4) - 0.055`, clamped to `[0,1]`). `Image.EncodePPM()` writes binary `P6`
(`P6\n<W> <H>\n255\n` + RGB bytes), applying `LinearToSRGB(ToneMap(linear))` and rounding
`x*255 + 0.5`.

`RenderCanonical(width, height, maxDepth)` renders `CanonicalScene()` from
`CanonicalCamera()` using `DefaultRenderer(maxDepth)`; `Render` multiplies radiance by
`Exposure` (default 1). The canonical scene (hollow glass sphere-difference, scaled rotated
box, metallic sphere, ground with shadows) is already defined. Hidden grading renders
64×48 at `maxDepth = 3` and requires PSNR ≥ 32 dB against the reference image.

---

## 4. Watertight meshing and export (`mesh.go`)

* `CSGNode.SDF(p)` returns signed distance (negative inside). Leaves: exact sphere, box and
  capped-cylinder SDFs in local space; transform local distances back to world space by
  the uniform scale factor (cube root of `|det|` of the linear transform). CSG ops:
  union `min`, intersection `max`, difference `max(a, -b)`.
* `SDFMesh(node, bounds, res)` samples the SDF on a `(res+1)³` grid inside `bounds` and
  extracts the zero level set with marching tetrahedra (or equivalent watertight marching
  method). Requirements:
  * vertices shared by adjacent tetrahedra/cubes must be **deduplicated** (key by grid edge
    or equivalent) so the result is a closed manifold;
  * winding must be consistent and outward (positive `SignedVolume`);
  * `IsWatertight()` is true: every undirected edge is used by exactly two triangles in
    opposite directions, no degenerate index triangles;
  * Euler characteristic `V - E + F` is 2 for a genus-0 shape (sphere minus an overlapping
    sphere dent) and 0 for a genus-1 shape (box minus a cylindrical through-hole);
  * `SignedVolume()` matches the analytic volume within 3% on those shapes.
* `EncodeOBJ` writes `v x y z` and 1-based `f i j k`; `EncodeSTL` writes binary STL
  (80-byte header, little-endian uint32 triangle count, 50 bytes per triangle: normal,
  3 vertices, uint16 attribute byte count).

---

## Verification

`go test -race ./...` currently fails on the starter. Hidden tests check exact CSG hits,
BVH equivalence and node-visit budgets, optical formulas/TIR/energy bounds, shadow bias,
mesh topology/volume/export, and PSNR of the canonical render.
''',
}

_T1_ORACLE: dict[str, str] = {
    "vec3.go": r'''package csg3d

import "math"

// Vec3 is a 3D vector of float64 components.
type Vec3 struct {
	X, Y, Z float64
}

// V constructs a Vec3.
func V(x, y, z float64) Vec3 { return Vec3{x, y, z} }

func (v Vec3) Add(o Vec3) Vec3    { return Vec3{v.X + o.X, v.Y + o.Y, v.Z + o.Z} }
func (v Vec3) Sub(o Vec3) Vec3    { return Vec3{v.X - o.X, v.Y - o.Y, v.Z - o.Z} }
func (v Vec3) Mul(s float64) Vec3 { return Vec3{v.X * s, v.Y * s, v.Z * s} }
func (v Vec3) Div(s float64) Vec3 { return Vec3{v.X / s, v.Y / s, v.Z / s} }
func (v Vec3) MulV(o Vec3) Vec3   { return Vec3{v.X * o.X, v.Y * o.Y, v.Z * o.Z} }
func (v Vec3) Neg() Vec3          { return Vec3{-v.X, -v.Y, -v.Z} }

func (v Vec3) Dot(o Vec3) float64 { return v.X*o.X + v.Y*o.Y + v.Z*o.Z }

func (v Vec3) Cross(o Vec3) Vec3 {
	return Vec3{
		v.Y*o.Z - v.Z*o.Y,
		v.Z*o.X - v.X*o.Z,
		v.X*o.Y - v.Y*o.X,
	}
}

func (v Vec3) LengthSq() float64 { return v.Dot(v) }
func (v Vec3) Length() float64   { return math.Sqrt(v.LengthSq()) }

func (v Vec3) Normalize() Vec3 {
	l := v.Length()
	if l == 0 {
		return Vec3{}
	}
	return v.Div(l)
}

// Reflect reflects direction v about unit normal n (v pointing toward the surface).
func (v Vec3) Reflect(n Vec3) Vec3 {
	return v.Sub(n.Mul(2 * v.Dot(n)))
}

func (v Vec3) Abs() Vec3 {
	return Vec3{math.Abs(v.X), math.Abs(v.Y), math.Abs(v.Z)}
}

func (v Vec3) Min(o Vec3) Vec3 {
	return Vec3{math.Min(v.X, o.X), math.Min(v.Y, o.Y), math.Min(v.Z, o.Z)}
}

func (v Vec3) Max(o Vec3) Vec3 {
	return Vec3{math.Max(v.X, o.X), math.Max(v.Y, o.Y), math.Max(v.Z, o.Z)}
}

// Comp returns component i (0=X, 1=Y, 2=Z).
func (v Vec3) Comp(i int) float64 {
	switch i {
	case 0:
		return v.X
	case 1:
		return v.Y
	default:
		return v.Z
	}
}

// Mat3 is a 3x3 matrix stored row-major.
type Mat3 [3][3]float64

func (m Mat3) MulVec(v Vec3) Vec3 {
	return Vec3{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z,
	}
}

// Mat4 is a 4x4 matrix stored row-major and applied to column vectors: v' = M * v.
type Mat4 [4][4]float64

func Identity() Mat4 {
	var m Mat4
	m[0][0], m[1][1], m[2][2], m[3][3] = 1, 1, 1, 1
	return m
}

func Translate(x, y, z float64) Mat4 {
	m := Identity()
	m[0][3], m[1][3], m[2][3] = x, y, z
	return m
}

func Scale(x, y, z float64) Mat4 {
	m := Identity()
	m[0][0], m[1][1], m[2][2] = x, y, z
	return m
}

func RotateX(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[1][1], m[1][2] = c, -s
	m[2][1], m[2][2] = s, c
	return m
}

func RotateY(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][2] = c, s
	m[2][0], m[2][2] = -s, c
	return m
}

func RotateZ(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][1] = c, -s
	m[1][0], m[1][1] = s, c
	return m
}

// Mul returns m * n (apply n first, then m).
func (m Mat4) Mul(n Mat4) Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			var s float64
			for k := 0; k < 4; k++ {
				s += m[r][k] * n[k][c]
			}
			out[r][c] = s
		}
	}
	return out
}

func (m Mat4) Transpose() Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = m[c][r]
		}
	}
	return out
}

// TransformPoint applies the affine matrix to a point (w = 1).
func (m Mat4) TransformPoint(p Vec3) Vec3 {
	x := m[0][0]*p.X + m[0][1]*p.Y + m[0][2]*p.Z + m[0][3]
	y := m[1][0]*p.X + m[1][1]*p.Y + m[1][2]*p.Z + m[1][3]
	z := m[2][0]*p.X + m[2][1]*p.Y + m[2][2]*p.Z + m[2][3]
	w := m[3][0]*p.X + m[3][1]*p.Y + m[3][2]*p.Z + m[3][3]
	if w != 0 && w != 1 {
		return Vec3{x / w, y / w, z / w}
	}
	return Vec3{x, y, z}
}

// TransformDir applies the linear part of the matrix to a direction (w = 0).
func (m Mat4) TransformDir(d Vec3) Vec3 {
	return Vec3{
		m[0][0]*d.X + m[0][1]*d.Y + m[0][2]*d.Z,
		m[1][0]*d.X + m[1][1]*d.Y + m[1][2]*d.Z,
		m[2][0]*d.X + m[2][1]*d.Y + m[2][2]*d.Z,
	}
}

func (m Mat4) det3() float64 {
	return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
}

// Inverse returns the inverse of an affine 4x4 matrix.
func (m Mat4) Inverse() Mat4 {
	a00, a01, a02 := m[0][0], m[0][1], m[0][2]
	a10, a11, a12 := m[1][0], m[1][1], m[1][2]
	a20, a21, a22 := m[2][0], m[2][1], m[2][2]
	det := a00*(a11*a22-a12*a21) - a01*(a10*a22-a12*a20) + a02*(a10*a21-a11*a20)
	if det == 0 {
		return Identity()
	}
	invDet := 1.0 / det
	var r Mat4
	r[0][0] = (a11*a22 - a12*a21) * invDet
	r[0][1] = (a02*a21 - a01*a22) * invDet
	r[0][2] = (a01*a12 - a02*a11) * invDet
	r[1][0] = (a12*a20 - a10*a22) * invDet
	r[1][1] = (a00*a22 - a02*a20) * invDet
	r[1][2] = (a02*a10 - a00*a12) * invDet
	r[2][0] = (a10*a21 - a11*a20) * invDet
	r[2][1] = (a01*a20 - a00*a21) * invDet
	r[2][2] = (a00*a11 - a01*a10) * invDet
	tx, ty, tz := m[0][3], m[1][3], m[2][3]
	r[0][3] = -(r[0][0]*tx + r[0][1]*ty + r[0][2]*tz)
	r[1][3] = -(r[1][0]*tx + r[1][1]*ty + r[1][2]*tz)
	r[2][3] = -(r[2][0]*tx + r[2][1]*ty + r[2][2]*tz)
	r[3][3] = 1
	return r
}

// NormalMatrix returns the inverse-transpose of the upper-left 3x3 submatrix,
// which correctly transforms normals under rotation and non-uniform scaling.
func (m Mat4) NormalMatrix() Mat3 {
	inv := m.Inverse()
	var n Mat3
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			n[r][c] = inv[c][r]
		}
	}
	return n
}
''',
    "ray.go": r'''package csg3d

import "math"

// Ray is a parametric ray: P(t) = Origin + t * Dir.
type Ray struct {
	Origin Vec3
	Dir    Vec3
}

func NewRay(origin, dir Vec3) Ray { return Ray{Origin: origin, Dir: dir} }

func (r Ray) At(t float64) Vec3 { return r.Origin.Add(r.Dir.Mul(t)) }

// InvDir returns the component-wise reciprocal of the ray direction.
// Zero components map to +Inf; the slab test guards zero components explicitly.
func (r Ray) InvDir() Vec3 {
	inv := func(x float64) float64 {
		if x == 0 {
			return math.Inf(1)
		}
		return 1.0 / x
	}
	return Vec3{inv(r.Dir.X), inv(r.Dir.Y), inv(r.Dir.Z)}
}

// AABB is an axis-aligned bounding box.
type AABB struct {
	Min, Max Vec3
}

func EmptyAABB() AABB {
	inf := math.Inf(1)
	return AABB{Min: Vec3{inf, inf, inf}, Max: Vec3{-inf, -inf, -inf}}
}

func (b AABB) IsEmpty() bool {
	return b.Min.X > b.Max.X || b.Min.Y > b.Max.Y || b.Min.Z > b.Max.Z
}

func (b AABB) Union(o AABB) AABB {
	if b.IsEmpty() {
		return o
	}
	if o.IsEmpty() {
		return b
	}
	return AABB{Min: b.Min.Min(o.Min), Max: b.Max.Max(o.Max)}
}

func (b AABB) Center() Vec3 { return b.Min.Add(b.Max).Mul(0.5) }
func (b AABB) Extent() Vec3 { return b.Max.Sub(b.Min) }

func (b AABB) SurfaceArea() float64 {
	e := b.Extent()
	if e.X <= 0 || e.Y <= 0 || e.Z <= 0 {
		return 0
	}
	return 2 * (e.X*e.Y + e.Y*e.Z + e.Z*e.X)
}

// Intersect performs a robust slab test.
//
// Zero direction components are handled without generating NaN: if the ray is
// parallel to a slab and its origin lies outside that slab, the ray misses;
// otherwise the slab imposes no constraint. Returns the clipped [tMin, tMax]
// interval and whether an intersection exists.
func (b AABB) Intersect(ray Ray, invDir Vec3, tMin, tMax float64) (float64, float64, bool) {
	for axis := 0; axis < 3; axis++ {
		o := ray.Origin.Comp(axis)
		d := ray.Dir.Comp(axis)
		lo := b.Min.Comp(axis)
		hi := b.Max.Comp(axis)
		if d == 0 {
			if o < lo || o > hi {
				return 0, 0, false
			}
			continue
		}
		inv := invDir.Comp(axis)
		if math.IsInf(inv, 0) || inv == 0 {
			inv = 1.0 / d
		}
		t0 := (lo - o) * inv
		t1 := (hi - o) * inv
		if t0 > t1 {
			t0, t1 = t1, t0
		}
		if t0 > tMin {
			tMin = t0
		}
		if t1 < tMax {
			tMax = t1
		}
		if tMin > tMax {
			return 0, 0, false
		}
	}
	return tMin, tMax, true
}

// IntersectRay computes the reciprocal direction and performs the slab test.
func (b AABB) IntersectRay(ray Ray, tMin, tMax float64) (float64, float64, bool) {
	return b.Intersect(ray, ray.InvDir(), tMin, tMax)
}
''',
    "csg.go": r'''package csg3d

import (
	"math"
	"sort"
)

// PrimKind enumerates analytic primitive types.
type PrimKind int

const (
	PrimSphere PrimKind = iota
	PrimBox
	PrimCylinder
)

// Primitive is an analytic convex solid in local space transformed into world space.
// Local shapes:
//   - PrimSphere:   |p| <= Radius
//   - PrimBox:      |p.x| <= Half.X, |p.y| <= Half.Y, |p.z| <= Half.Z
//   - PrimCylinder: x^2 + z^2 <= Radius^2 and |y| <= HalfHeight (capped, axis along Y)
type Primitive struct {
	Kind         PrimKind
	Material     *Material
	Transform    Mat4
	InvTransform Mat4
	NormalMat    Mat3
	Radius       float64
	Half         Vec3
	HalfHeight   float64
	Bounds       AABB
}

func newPrimitive(kind PrimKind, m Mat4, mat *Material, localMin, localMax Vec3) *Primitive {
	p := &Primitive{
		Kind:         kind,
		Material:     mat,
		Transform:    m,
		InvTransform: m.Inverse(),
		NormalMat:    m.NormalMatrix(),
	}
	// world-space bounds from the 8 transformed local corners
	b := EmptyAABB()
	for i := 0; i < 8; i++ {
		x := localMin.X
		if i&1 != 0 {
			x = localMax.X
		}
		y := localMin.Y
		if i&2 != 0 {
			y = localMax.Y
		}
		z := localMin.Z
		if i&4 != 0 {
			z = localMax.Z
		}
		w := m.TransformPoint(V(x, y, z))
		b = b.Union(AABB{Min: w, Max: w})
	}
	p.Bounds = b
	return p
}

func NewSphere(radius float64, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: V(-radius, -radius, -radius), Max: V(radius, radius, radius)}
	p := newPrimitive(PrimSphere, m, mat, local.Min, local.Max)
	p.Radius = radius
	return p
}

func NewBox(half Vec3, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: half.Neg(), Max: half}
	p := newPrimitive(PrimBox, m, mat, local.Min, local.Max)
	p.Half = half
	return p
}

func NewCylinder(radius, halfHeight float64, m Mat4, mat *Material) *Primitive {
	local := AABB{Min: V(-radius, -halfHeight, -radius), Max: V(radius, halfHeight, radius)}
	p := newPrimitive(PrimCylinder, m, mat, local.Min, local.Max)
	p.Radius = radius
	p.HalfHeight = halfHeight
	return p
}

// localInterval returns the interval [t0, t1] where the local ray is inside the
// primitive. It works for any ray origin (inside or outside) and keeps negative
// roots so CSG interval algebra remains exact.
func (p *Primitive) localInterval(o, d Vec3) (float64, float64, bool) {
	switch p.Kind {
	case PrimSphere:
		a := d.Dot(d)
		if a < 1e-18 {
			return 0, 0, false
		}
		b := 2 * o.Dot(d)
		c := o.Dot(o) - p.Radius*p.Radius
		disc := b*b - 4*a*c
		if disc < 0 {
			return 0, 0, false
		}
		sq := math.Sqrt(disc)
		t0 := (-b - sq) / (2 * a)
		t1 := (-b + sq) / (2 * a)
		if t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	case PrimBox:
		t0 := math.Inf(-1)
		t1 := math.Inf(1)
		for axis := 0; axis < 3; axis++ {
			oa := o.Comp(axis)
			da := d.Comp(axis)
			h := p.Half.Comp(axis)
			if math.Abs(da) < 1e-15 {
				if oa < -h || oa > h {
					return 0, 0, false
				}
				continue
			}
			ta := (-h - oa) / da
			tb := (h - oa) / da
			if ta > tb {
				ta, tb = tb, ta
			}
			if ta > t0 {
				t0 = ta
			}
			if tb < t1 {
				t1 = tb
			}
			if t0 >= t1 {
				return 0, 0, false
			}
		}
		if !isFinite(t0) || !isFinite(t1) || t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	case PrimCylinder:
		r := p.Radius
		h := p.HalfHeight
		// radial constraint: x^2 + z^2 <= r^2
		a := d.X*d.X + d.Z*d.Z
		b := 2 * (o.X*d.X + o.Z*d.Z)
		c := o.X*o.X + o.Z*o.Z - r*r
		r0, r1 := math.Inf(-1), math.Inf(1)
		if a < 1e-15 {
			if c > 0 {
				return 0, 0, false
			}
		} else {
			disc := b*b - 4*a*c
			if disc < 0 {
				return 0, 0, false
			}
			sq := math.Sqrt(disc)
			r0 = (-b - sq) / (2 * a)
			r1 = (-b + sq) / (2 * a)
		}
		// vertical constraint: |y| <= h
		y0, y1 := math.Inf(-1), math.Inf(1)
		if math.Abs(d.Y) < 1e-15 {
			if o.Y < -h || o.Y > h {
				return 0, 0, false
			}
		} else {
			ta := (-h - o.Y) / d.Y
			tb := (h - o.Y) / d.Y
			if ta > tb {
				ta, tb = tb, ta
			}
			y0, y1 = ta, tb
		}
		t0 := math.Max(r0, y0)
		t1 := math.Min(r1, y1)
		if !isFinite(t0) || !isFinite(t1) || t0 >= t1 || t1-t0 < 1e-12 {
			return 0, 0, false
		}
		return t0, t1, true
	}
	return 0, 0, false
}

func isFinite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// localNormal returns the outward unit normal of the primitive at local point pt.
func (p *Primitive) localNormal(pt Vec3) Vec3 {
	switch p.Kind {
	case PrimSphere:
		if p.Radius == 0 {
			return V(0, 1, 0)
		}
		return pt.Div(p.Radius).Normalize()
	case PrimBox:
		best := 0
		bestDiff := math.Inf(1)
		for axis := 0; axis < 3; axis++ {
			diff := math.Abs(math.Abs(pt.Comp(axis)) - p.Half.Comp(axis))
			if diff < bestDiff {
				bestDiff = diff
				best = axis
			}
		}
		var n Vec3
		sign := 1.0
		if pt.Comp(best) < 0 {
			sign = -1.0
		}
		switch best {
		case 0:
			n.X = sign
		case 1:
			n.Y = sign
		default:
			n.Z = sign
		}
		return n
	case PrimCylinder:
		if math.Abs(pt.Y) >= p.HalfHeight-1e-7 {
			if pt.Y >= 0 {
				return V(0, 1, 0)
			}
			return V(0, -1, 0)
		}
		return V(pt.X, 0, pt.Z).Normalize()
	}
	return V(0, 1, 0)
}

// BoundaryHit records the surface properties at an interval endpoint.
type BoundaryHit struct {
	Point    Vec3
	Normal   Vec3
	Material *Material
}

// Span is a solid interval [Start, End] along a ray with the boundary hits at
// each endpoint. Normals always point out of the solid.
type Span struct {
	Start, End float64
	StartHit   BoundaryHit
	EndHit     BoundaryHit
}

// span computes the world-space solid interval of the primitive along ray.
func (p *Primitive) span(ray Ray) (Span, bool) {
	lo := p.InvTransform.TransformPoint(ray.Origin)
	ld := p.InvTransform.TransformDir(ray.Dir)
	t0, t1, ok := p.localInterval(lo, ld)
	if !ok {
		return Span{}, false
	}
	p0 := lo.Add(ld.Mul(t0))
	p1 := lo.Add(ld.Mul(t1))
	n0 := p.NormalMat.MulVec(p.localNormal(p0)).Normalize()
	n1 := p.NormalMat.MulVec(p.localNormal(p1)).Normalize()
	return Span{
		Start: t0,
		End:   t1,
		StartHit: BoundaryHit{
			Point:    ray.At(t0),
			Normal:   n0,
			Material: p.Material,
		},
		EndHit: BoundaryHit{
			Point:    ray.At(t1),
			Normal:   n1,
			Material: p.Material,
		},
	}, true
}

// Hit is a ray/CSG surface intersection.
type Hit struct {
	T        float64
	Point    Vec3
	Normal   Vec3 // outward unit normal of the solid
	Material *Material
	Inside   bool // true when the ray is leaving the solid (origin was inside)
}

// IntersectPrimitive intersects a ray with a single primitive, returning the
// first hit with T in [tMin, tMax). It is the brute-force reference for BVH tests.
func IntersectPrimitive(p *Primitive, ray Ray, tMin, tMax float64) (Hit, bool) {
	sp, ok := p.span(ray)
	if !ok {
		return Hit{}, false
	}
	if sp.Start >= tMin && sp.Start < tMax {
		return Hit{T: sp.Start, Point: sp.StartHit.Point, Normal: sp.StartHit.Normal, Material: sp.StartHit.Material, Inside: false}, true
	}
	if sp.Start < tMin && sp.End > tMin && sp.End < tMax {
		return Hit{T: sp.End, Point: sp.EndHit.Point, Normal: sp.EndHit.Normal, Material: sp.EndHit.Material, Inside: true}, true
	}
	return Hit{}, false
}

// CSGOp enumerates CSG tree operations.
type CSGOp int

const (
	OpLeaf CSGOp = iota
	OpUnion
	OpIntersection
	OpDifference
)

// CSGNode is a node in a CSG tree.
type CSGNode struct {
	Op          CSGOp
	Prim        *Primitive
	Left, Right *CSGNode
	Bounds      AABB
}

func Leaf(p *Primitive) *CSGNode {
	return &CSGNode{Op: OpLeaf, Prim: p, Bounds: p.Bounds}
}

func Union(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpUnion, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

func Intersection(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpIntersection, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

func Difference(a, b *CSGNode) *CSGNode {
	return &CSGNode{Op: OpDifference, Left: a, Right: b, Bounds: a.Bounds.Union(b.Bounds)}
}

func flipped(h BoundaryHit) BoundaryHit {
	h.Normal = h.Normal.Neg()
	return h
}

func unionSpans(a, b []Span) []Span {
	all := make([]Span, 0, len(a)+len(b))
	all = append(all, a...)
	all = append(all, b...)
	if len(all) == 0 {
		return nil
	}
	sort.SliceStable(all, func(i, j int) bool { return all[i].Start < all[j].Start })
	out := make([]Span, 0, len(all))
	for _, sp := range all {
		if len(out) == 0 {
			out = append(out, sp)
			continue
		}
		cur := &out[len(out)-1]
		if sp.Start <= cur.End+1e-12 {
			if sp.End > cur.End {
				cur.End = sp.End
				cur.EndHit = sp.EndHit
			}
		} else {
			out = append(out, sp)
		}
	}
	return out
}

func intersectSpans(a, b []Span) []Span {
	var out []Span
	for _, sa := range a {
		for _, sb := range b {
			start := math.Max(sa.Start, sb.Start)
			end := math.Min(sa.End, sb.End)
			if start >= end || end-start < 1e-12 {
				continue
			}
			var sh, eh BoundaryHit
			if sa.Start >= sb.Start {
				sh = sa.StartHit
			} else {
				sh = sb.StartHit
			}
			if sa.End <= sb.End {
				eh = sa.EndHit
			} else {
				eh = sb.EndHit
			}
			out = append(out, Span{Start: start, End: end, StartHit: sh, EndHit: eh})
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out
}

// differenceSpans computes A \ B on interval sets. B's boundaries become
// boundaries of the result with flipped normals.
func differenceSpans(a, b []Span) []Span {
	var out []Span
	for _, sa := range a {
		cur := sa
		alive := true
		for _, sb := range b {
			if !alive {
				break
			}
			if sb.End <= cur.Start || sb.Start >= cur.End {
				continue
			}
			if sb.Start > cur.Start {
				out = append(out, Span{
					Start:    cur.Start,
					End:      sb.Start,
					StartHit: cur.StartHit,
					EndHit:   flipped(sb.StartHit),
				})
			}
			if sb.End < cur.End {
				cur = Span{
					Start:    sb.End,
					End:      cur.End,
					StartHit: flipped(sb.EndHit),
					EndHit:   cur.EndHit,
				}
			} else {
				alive = false
			}
		}
		if alive && cur.End-cur.Start >= 1e-12 {
			out = append(out, cur)
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].Start < out[j].Start })
	return out
}

// Spans returns the solid intervals of the CSG tree along ray, sorted and disjoint.
func (n *CSGNode) Spans(ray Ray) []Span {
	if n == nil {
		return nil
	}
	switch n.Op {
	case OpLeaf:
		if n.Prim == nil {
			return nil
		}
		if sp, ok := n.Prim.span(ray); ok {
			return []Span{sp}
		}
		return nil
	case OpUnion:
		return unionSpans(n.Left.Spans(ray), n.Right.Spans(ray))
	case OpIntersection:
		return intersectSpans(n.Left.Spans(ray), n.Right.Spans(ray))
	case OpDifference:
		return differenceSpans(n.Left.Spans(ray), n.Right.Spans(ray))
	}
	return nil
}

// TraceCSG returns the first CSG surface hit along ray in [tMin, tMax).
// If the ray starts inside the solid, the exit boundary is returned with Inside=true.
func TraceCSG(node *CSGNode, ray Ray, tMin, tMax float64) (Hit, bool) {
	if node == nil {
		return Hit{}, false
	}
	spans := node.Spans(ray)
	for _, sp := range spans {
		if sp.End <= tMin {
			continue
		}
		if sp.Start >= tMax {
			break
		}
		if sp.Start >= tMin {
			if sp.StartHit.Normal.LengthSq() > 0 {
				return Hit{
					T:        sp.Start,
					Point:    sp.StartHit.Point,
					Normal:   sp.StartHit.Normal,
					Material: sp.StartHit.Material,
					Inside:   false,
				}, true
			}
			continue
		}
		// tMin lies inside this span: next boundary is the exit surface.
		if sp.End < tMax {
			return Hit{
				T:        sp.End,
				Point:    sp.EndHit.Point,
				Normal:   sp.EndHit.Normal,
				Material: sp.EndHit.Material,
				Inside:   true,
			}, true
		}
	}
	return Hit{}, false
}
''',
    "bvh.go": r'''package csg3d

import (
	"math"
	"sort"
)

// BVHNode is one node of a binary bounding volume hierarchy.
// Leaves have Left == -1 and reference Prims[Start : Start+Count].
type BVHNode struct {
	Bounds       AABB
	Left, Right  int
	Start, Count int
}

// BVH is a surface-area-heuristic bounding volume hierarchy over primitives.
type BVH struct {
	Nodes []BVHNode
	Prims []*Primitive
}

// BuildBVH builds a SAH BVH over prims. The tree is a full binary tree with one
// primitive per leaf, so Len() == 2*len(prims)-1 for len(prims) > 0.
func BuildBVH(prims []*Primitive) *BVH {
	b := &BVH{Prims: append([]*Primitive(nil), prims...)}
	if len(b.Prims) == 0 {
		return b
	}
	b.Nodes = append(b.Nodes, BVHNode{})
	b.buildNode(0, 0, len(b.Prims))
	return b
}

func (b *BVH) buildNode(nodeIdx, start, end int) {
	bounds := EmptyAABB()
	centroids := EmptyAABB()
	for i := start; i < end; i++ {
		bounds = bounds.Union(b.Prims[i].Bounds)
		c := b.Prims[i].Bounds.Center()
		centroids = centroids.Union(AABB{Min: c, Max: c})
	}
	b.Nodes[nodeIdx].Bounds = bounds
	count := end - start
	if count <= 1 {
		b.Nodes[nodeIdx].Left = -1
		b.Nodes[nodeIdx].Right = -1
		b.Nodes[nodeIdx].Start = start
		b.Nodes[nodeIdx].Count = count
		return
	}

	parentSA := bounds.SurfaceArea()
	bestAxis := -1
	bestSplit := -1
	bestCost := math.Inf(1)

	centroid := func(p *Primitive) Vec3 { return p.Bounds.Center() }

	for axis := 0; axis < 3; axis++ {
		if centroids.Extent().Comp(axis) <= 1e-12 {
			continue
		}
		sub := b.Prims[start:end]
		sort.Slice(sub, func(i, j int) bool {
			return centroid(sub[i]).Comp(axis) < centroid(sub[j]).Comp(axis)
		})
		leftArea := make([]float64, count)
		rightArea := make([]float64, count)
		acc := EmptyAABB()
		for i := 0; i < count-1; i++ {
			acc = acc.Union(sub[i].Bounds)
			leftArea[i] = acc.SurfaceArea()
		}
		acc = EmptyAABB()
		for i := count - 1; i > 0; i-- {
			acc = acc.Union(sub[i].Bounds)
			rightArea[i] = acc.SurfaceArea()
		}
		for i := 0; i < count-1; i++ {
			nLeft := float64(i + 1)
			nRight := float64(count - i - 1)
			var cost float64
			if parentSA > 0 {
				cost = 1.0 + (leftArea[i]*nLeft+rightArea[i+1]*nRight)/parentSA
			} else {
				cost = nLeft + nRight
			}
			if cost < bestCost {
				bestCost = cost
				bestAxis = axis
				bestSplit = i + 1
			}
		}
	}

	// SAH leaf cost is `count` primitive tests; always split when a split exists for count > 2.
	if bestAxis < 0 || bestSplit <= 0 || bestSplit >= count || float64(count) <= bestCost {
		b.Nodes[nodeIdx].Left = -1
		b.Nodes[nodeIdx].Right = -1
		b.Nodes[nodeIdx].Start = start
		b.Nodes[nodeIdx].Count = count
		return
	}

	sub := b.Prims[start:end]
	sort.Slice(sub, func(i, j int) bool {
		return centroid(sub[i]).Comp(bestAxis) < centroid(sub[j]).Comp(bestAxis)
	})

	leftIdx := len(b.Nodes)
	b.Nodes = append(b.Nodes, BVHNode{})
	rightIdx := len(b.Nodes)
	b.Nodes = append(b.Nodes, BVHNode{})
	b.Nodes[nodeIdx].Left = leftIdx
	b.Nodes[nodeIdx].Right = rightIdx
	b.Nodes[nodeIdx].Start = start
	b.Nodes[nodeIdx].Count = 0

	b.buildNode(leftIdx, start, start+bestSplit)
	b.buildNode(rightIdx, start+bestSplit, end)
}

// Len returns the number of BVH nodes.
func (b *BVH) Len() int { return len(b.Nodes) }

// PrimitiveCount returns the number of primitives indexed by the BVH.
func (b *BVH) PrimitiveCount() int { return len(b.Prims) }

// Intersect returns the nearest primitive hit along ray in [tMin, tMax).
func (b *BVH) Intersect(ray Ray, tMin, tMax float64) (Hit, bool) {
	h, ok, _ := b.IntersectWithStats(ray, tMin, tMax)
	return h, ok
}

// IntersectWithStats is like Intersect but also returns the number of BVH nodes
// visited during traversal (a node counts as visited when its AABB passes the
// slab test and the node is traversed). A brute-force scan visits every leaf;
// a well-built SAH BVH visits only a small fraction of nodes per ray.
func (b *BVH) IntersectWithStats(ray Ray, tMin, tMax float64) (Hit, bool, int) {
	if len(b.Nodes) == 0 {
		return Hit{}, false, 0
	}
	invDir := ray.InvDir()
	bestT := tMax
	var best Hit
	found := false
	visits := 0

	stack := make([]int, 0, 64)
	if _, _, ok := b.Nodes[0].Bounds.Intersect(ray, invDir, tMin, bestT); ok {
		stack = append(stack, 0)
	}
	for len(stack) > 0 {
		idx := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		node := &b.Nodes[idx]
		visits++
		if node.Left < 0 {
			for i := node.Start; i < node.Start+node.Count; i++ {
				if hit, ok := IntersectPrimitive(b.Prims[i], ray, tMin, bestT); ok {
					if !found || hit.T < bestT {
						best = hit
						bestT = hit.T
						found = true
					}
				}
			}
			continue
		}
		left := &b.Nodes[node.Left]
		right := &b.Nodes[node.Right]
		lt0, _, lhit := left.Bounds.Intersect(ray, invDir, tMin, bestT)
		rt0, _, rhit := right.Bounds.Intersect(ray, invDir, tMin, bestT)
		switch {
		case lhit && rhit:
			if lt0 <= rt0 {
				stack = append(stack, node.Right, node.Left)
			} else {
				stack = append(stack, node.Left, node.Right)
			}
		case lhit:
			stack = append(stack, node.Left)
		case rhit:
			stack = append(stack, node.Right)
		}
	}
	return best, found, visits
}
''',
    "material.go": r'''package csg3d

import "math"

// Material describes a physically based surface.
type Material struct {
	Albedo       Vec3
	Emission     Vec3
	Metallic     float64 // 0 = dielectric, 1 = metal
	Roughness    float64 // 0..1 (informational for the ray tracer)
	IOR          float64 // index of refraction (used when Transmission > 0)
	Transmission float64 // 0 = opaque, 1 = clear glass
	Absorption   Vec3    // Beer-Lambert absorption coefficient per unit length
}

func DiffuseMat(albedo Vec3) *Material {
	return &Material{Albedo: albedo, IOR: 1.0}
}

func MetalMat(albedo Vec3, roughness float64) *Material {
	return &Material{Albedo: albedo, Metallic: 1.0, Roughness: roughness, IOR: 1.0}
}

func GlassMat(ior float64, absorption Vec3) *Material {
	if ior <= 0 {
		ior = 1.5
	}
	return &Material{Albedo: V(1, 1, 1), IOR: ior, Transmission: 1.0, Absorption: absorption}
}

// FresnelSchlickCos evaluates scalar Schlick Fresnel reflectance.
func FresnelSchlickCos(cosTheta, F0 float64) float64 {
	if cosTheta < 0 {
		cosTheta = 0
	}
	if cosTheta > 1 {
		cosTheta = 1
	}
	m := 1.0 - cosTheta
	return F0 + (1.0-F0)*m*m*m*m*m
}

// FresnelSchlick evaluates Schlick Fresnel reflectance component-wise.
func FresnelSchlick(cosTheta float64, F0 Vec3) Vec3 {
	return Vec3{
		FresnelSchlickCos(cosTheta, F0.X),
		FresnelSchlickCos(cosTheta, F0.Y),
		FresnelSchlickCos(cosTheta, F0.Z),
	}
}

// FresnelF0 returns the normal-incidence reflectance for a material:
//   - metallic surfaces use their albedo,
//   - glass (Transmission > 0) uses ((IOR-1)/(IOR+1))^2,
//   - opaque dielectrics use 0.04.
func FresnelF0(m *Material) Vec3 {
	if m == nil {
		return V(0.04, 0.04, 0.04)
	}
	if m.Metallic >= 1.0 {
		return m.Albedo
	}
	if m.Transmission > 0 {
		n := m.IOR
		if n <= 0 {
			n = 1.5
		}
		r := (n - 1.0) / (n + 1.0)
		f0 := r * r
		return V(f0, f0, f0)
	}
	return V(0.04, 0.04, 0.04)
}

// ReflectDir reflects incident direction I about unit normal N (I points toward the surface).
func ReflectDir(I, N Vec3) Vec3 {
	return I.Sub(N.Mul(2.0 * I.Dot(N)))
}

// Refract computes the unit transmitted direction using Snell's law.
//
// I is the unit incident direction pointing toward the surface; N is the unit
// normal facing against I (dot(I, N) < 0; if N is given facing the same way it
// is flipped first). eta is n1 / n2 (incident IOR over transmitted IOR).
// Returns (T, true) on success, or (Vec3{}, false) on total internal reflection.
func Refract(I, N Vec3, eta float64) (Vec3, bool) {
	I = I.Normalize()
	N = N.Normalize()
	cosI := -I.Dot(N)
	if cosI < 0 {
		N = N.Neg()
		cosI = -cosI
	}
	if cosI > 1 {
		cosI = 1
	}
	sin2T := eta * eta * (1.0 - cosI*cosI)
	if sin2T > 1.0 {
		return Vec3{}, false
	}
	cosT := math.Sqrt(math.Max(0, 1.0-sin2T))
	T := I.Mul(eta).Add(N.Mul(eta*cosI - cosT))
	return T.Normalize(), true
}

// BeerLambert returns exp(-absorption * distance) component-wise.
func BeerLambert(absorption Vec3, distance float64) Vec3 {
	if distance <= 0 {
		return V(1, 1, 1)
	}
	return Vec3{
		math.Exp(-absorption.X * distance),
		math.Exp(-absorption.Y * distance),
		math.Exp(-absorption.Z * distance),
	}
}
''',
    "renderer.go": r'''package csg3d

import (
	"bytes"
	"fmt"
	"math"
	"os"
)

// Light is a point light.
type Light struct {
	Position  Vec3
	Color     Vec3
	Intensity float64
}

// Scene is a CSG root with lighting and environment settings.
type Scene struct {
	Root       *CSGNode
	Background Vec3
	Lights     []Light
	Ambient    Vec3
}

// Camera is a pinhole perspective camera.
type Camera struct {
	Position Vec3
	Target   Vec3
	Up       Vec3
	FOVY     float64 // vertical field of view in degrees
	Width    int
	Height   int
}

// Renderer holds global ray tracing parameters.
type Renderer struct {
	MaxDepth    int     // maximum reflection / refraction bounces
	Eps         float64 // ray and shadow bias epsilon
	Exposure    float64 // linear exposure applied before tone mapping
	MaxDistance float64 // maximum primary/secondary ray distance
}

func DefaultRenderer(maxDepth int) *Renderer {
	return &Renderer{MaxDepth: maxDepth, Eps: 1e-4, Exposure: 1.0, MaxDistance: 1e6}
}

// Image is a linear RGB image stored row-major from the top-left.
type Image struct {
	Width, Height int
	Pix           []Vec3
}

func (im *Image) At(x, y int) Vec3 {
	return im.Pix[y*im.Width+x]
}

// InShadow tests whether the point p (with surface normal n) is occluded from
// lightPos by the scene. The origin is offset along the normal by the renderer
// epsilon to avoid self-intersection (shadow acne) while remaining small enough
// not to detach contact shadows (peter-panning).
func (rd *Renderer) InShadow(scene *Scene, p, n, lightPos Vec3) bool {
	if scene == nil || scene.Root == nil {
		return false
	}
	toLight := lightPos.Sub(p)
	dist := toLight.Length()
	if dist < 1e-9 {
		return false
	}
	Ldir := toLight.Div(dist)
	origin := p.Add(n.Normalize().Mul(rd.Eps))
	_, hit := TraceCSG(scene.Root, Ray{Origin: origin, Dir: Ldir}, rd.Eps, dist-rd.Eps)
	return hit
}

func (rd *Renderer) traceMaybeAbsorbed(scene *Scene, origin, dir Vec3, insideGlass bool, absorption Vec3, depth int) Vec3 {
	r := Ray{Origin: origin, Dir: dir}
	if insideGlass {
		if next, ok := TraceCSG(scene.Root, r, rd.Eps, rd.MaxDistance); ok {
			return rd.radiance(scene, r, depth).MulV(BeerLambert(absorption, next.T))
		}
	}
	return rd.radiance(scene, r, depth)
}

func (rd *Renderer) radiance(scene *Scene, ray Ray, depth int) Vec3 {
	hit, ok := TraceCSG(scene.Root, ray, rd.Eps, rd.MaxDistance)
	if !ok {
		return scene.Background
	}
	return rd.shadeHit(scene, ray, hit, depth)
}

func (rd *Renderer) shadeHit(scene *Scene, ray Ray, hit Hit, depth int) Vec3 {
	m := hit.Material
	if m == nil {
		m = &Material{Albedo: V(0.5, 0.5, 0.5), IOR: 1.5}
	}
	if m.Emission.LengthSq() > 0 {
		return m.Emission
	}

	I := ray.Dir.Normalize()
	Ng := hit.Normal.Normalize()
	frontFace := I.Dot(Ng) < 0
	N := Ng
	if !frontFace {
		N = Ng.Neg()
	}
	cosI := -I.Dot(N)
	if cosI < 0 {
		cosI = 0
	}
	F := FresnelSchlick(cosI, FresnelF0(m))
	oneMinusF := V(1, 1, 1).Sub(F)

	if m.Transmission > 0 && depth < rd.MaxDepth {
		ior := m.IOR
		if ior <= 0 {
			ior = 1.5
		}
		// Reflection stays on the incident side.
		Rdir := ReflectDir(I, N).Normalize()
		refl := rd.traceMaybeAbsorbed(scene, hit.Point.Add(N.Mul(rd.Eps)), Rdir, hit.Inside, m.Absorption, depth+1)

		eta := 1.0 / ior
		if hit.Inside {
			eta = ior
		}
		tDir, ok := Refract(I, N, eta)
		if !ok {
			// Total internal reflection: all energy is reflected.
			return refl
		}
		// Transmitted ray stays on the opposite side of N; it is inside glass
		// exactly when the current hit is an entry hit.
		refr := rd.traceMaybeAbsorbed(scene, hit.Point.Sub(N.Mul(rd.Eps)), tDir, !hit.Inside, m.Absorption, depth+1)
		return refl.MulV(F).Add(refr.MulV(oneMinusF))
	}

	if m.Transmission > 0 {
		// Depth limit reached inside a transmissive material: no further transport.
		return Vec3{}
	}

	out := m.Emission
	kD := oneMinusF.Mul(1.0 - m.Metallic)

	for _, l := range scene.Lights {
		toLight := l.Position.Sub(hit.Point)
		dist := toLight.Length()
		if dist < 1e-9 {
			continue
		}
		Ldir := toLight.Div(dist)
		nDotL := N.Dot(Ldir)
		if nDotL <= 0 {
			continue
		}
		if rd.InShadow(scene, hit.Point, N, l.Position) {
			continue
		}
		atten := 1.0 / (1.0 + 0.015*dist*dist)
		rad := l.Color.Mul(l.Intensity * atten * nDotL)
		diffuse := m.Albedo.MulV(kD).Mul(1.0 / math.Pi)
		out = out.Add(diffuse.MulV(rad))
	}

	if scene.Ambient.LengthSq() > 0 {
		out = out.Add(m.Albedo.MulV(kD).MulV(scene.Ambient))
	}

	if depth < rd.MaxDepth {
		Rdir := ReflectDir(I, N).Normalize()
		refl := rd.radiance(scene, Ray{Origin: hit.Point.Add(N.Mul(rd.Eps)), Dir: Rdir}, depth+1)
		out = out.Add(refl.MulV(F))
	}
	return out
}

// ToneMap applies a per-channel Reinhard tone map after clamping negatives.
func ToneMap(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		return x / (1.0 + x)
	}
	return V(f(c.X), f(c.Y), f(c.Z))
}

// LinearToSRGB converts a linear [0,1] color to sRGB.
func LinearToSRGB(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 1
		}
		if x <= 0.0031308 {
			return 12.92 * x
		}
		return 1.055*math.Pow(x, 1.0/2.4) - 0.055
	}
	return V(f(c.X), f(c.Y), f(c.Z))
}

// Render renders the scene from cam into a linear RGB image of width x height.
func (rd *Renderer) Render(scene *Scene, cam Camera, width, height int) *Image {
	img := &Image{Width: width, Height: height, Pix: make([]Vec3, width*height)}
	forward := cam.Target.Sub(cam.Position).Normalize()
	right := forward.Cross(cam.Up).Normalize()
	trueUp := right.Cross(forward)
	aspect := float64(width) / float64(height)
	tanHalf := math.Tan(cam.FOVY * math.Pi / 360.0)
	exposure := rd.Exposure
	if exposure <= 0 {
		exposure = 1.0
	}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			ndcX := (2.0*(float64(x)+0.5)/float64(width) - 1.0) * aspect * tanHalf
			ndcY := (1.0 - 2.0*(float64(y)+0.5)/float64(height)) * tanHalf
			dir := forward.Add(right.Mul(ndcX)).Add(trueUp.Mul(ndcY)).Normalize()
			col := rd.radiance(scene, Ray{Origin: cam.Position, Dir: dir}, 0)
			img.Pix[y*width+x] = col.Mul(exposure)
		}
	}
	return img
}

// EncodePPM encodes the image as binary PPM (P6), applying Reinhard tone mapping
// and the sRGB transfer curve.
func (im *Image) EncodePPM() []byte {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "P6\n%d %d\n255\n", im.Width, im.Height)
	out := make([]byte, 0, len(im.Pix)*3)
	toByte := func(x float64) byte {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 255
		}
		return byte(x*255.0 + 0.5)
	}
	for _, p := range im.Pix {
		s := LinearToSRGB(ToneMap(p))
		out = append(out, toByte(s.X), toByte(s.Y), toByte(s.Z))
	}
	buf.Write(out)
	return buf.Bytes()
}

// WritePPM writes a binary PPM file.
func WritePPM(path string, im *Image) error {
	return os.WriteFile(path, im.EncodePPM(), 0o644)
}

// CanonicalScene is the fixed reference scene used for the rendered-image check:
// a hollow glass sphere shell, a scaled rotated box, a metallic sphere and a
// ground plane with two point lights.
func CanonicalScene() *Scene {
	groundMat := &Material{Albedo: V(0.50, 0.52, 0.57), Roughness: 0.9, IOR: 1.0}
	ground := NewBox(V(10, 0.05, 10), Translate(0, -0.05, 0), groundMat)

	glassMat := GlassMat(1.5, V(0.08, 0.03, 0.02))
	outer := NewSphere(1.0, Translate(-0.9, 1.0, 0.2), glassMat)
	inner := NewSphere(0.85, Translate(-0.9, 1.0, 0.2), glassMat)
	glassShell := Difference(Leaf(outer), Leaf(inner))

	boxMat := &Material{Albedo: V(0.85, 0.28, 0.18), Roughness: 0.5, IOR: 1.0}
	boxM := Translate(1.5, 0.52, -0.4).Mul(RotateY(0.6)).Mul(RotateX(0.22)).Mul(Scale(1.15, 0.8, 0.9))
	box := NewBox(V(0.5, 0.5, 0.5), boxM, boxMat)

	metalMat := MetalMat(V(0.85, 0.78, 0.65), 0.15)
	ball := NewSphere(0.48, Translate(0.45, 0.48, 1.25), metalMat)

	root := Union(Union(Leaf(ground), glassShell), Union(Leaf(box), Leaf(ball)))
	return &Scene{
		Root:       root,
		Background: V(0.07, 0.09, 0.14),
		Lights: []Light{
			{Position: V(4.5, 6.5, 3.5), Color: V(1.0, 0.97, 0.92), Intensity: 12.0},
			{Position: V(-5.0, 3.0, -2.0), Color: V(0.55, 0.65, 0.85), Intensity: 3.5},
		},
		Ambient: V(0.03, 0.035, 0.045),
	}
}

// CanonicalCamera is the fixed reference camera for the rendered-image check.
func CanonicalCamera() Camera {
	return Camera{
		Position: V(3.4, 2.5, 4.9),
		Target:   V(-0.1, 0.95, 0.1),
		Up:       V(0, 1, 0),
		FOVY:     38,
	}
}

// RenderCanonical renders CanonicalScene() from CanonicalCamera().
func RenderCanonical(width, height, maxDepth int) *Image {
	rd := DefaultRenderer(maxDepth)
	return rd.Render(CanonicalScene(), CanonicalCamera(), width, height)
}
''',
    "mesh.go": r'''package csg3d

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
)

// SDF returns the signed distance to the CSG solid (negative inside, positive
// outside). It is exact for rigid transforms and uniform scales; for
// non-uniform scales the local distance is rescaled by the cube root of the
// linear determinant, which is a standard approximation.
func (n *CSGNode) SDF(p Vec3) float64 {
	if n == nil {
		return 1
	}
	switch n.Op {
	case OpLeaf:
		if n.Prim == nil {
			return 1
		}
		l := n.Prim.InvTransform.TransformPoint(p)
		return n.Prim.localSDF(l) * n.Prim.sdfScale()
	case OpUnion:
		return math.Min(n.Left.SDF(p), n.Right.SDF(p))
	case OpIntersection:
		return math.Max(n.Left.SDF(p), n.Right.SDF(p))
	case OpDifference:
		return math.Max(n.Left.SDF(p), -n.Right.SDF(p))
	}
	return 1
}

func (p *Primitive) localSDF(l Vec3) float64 {
	switch p.Kind {
	case PrimSphere:
		return l.Length() - p.Radius
	case PrimBox:
		q := Vec3{math.Abs(l.X) - p.Half.X, math.Abs(l.Y) - p.Half.Y, math.Abs(l.Z) - p.Half.Z}
		outside := V(math.Max(q.X, 0), math.Max(q.Y, 0), math.Max(q.Z, 0)).Length()
		inside := math.Min(math.Max(q.X, math.Max(q.Y, q.Z)), 0)
		return outside + inside
	case PrimCylinder:
		dr := math.Hypot(l.X, l.Z) - p.Radius
		dy := math.Abs(l.Y) - p.HalfHeight
		outside := math.Hypot(math.Max(dr, 0), math.Max(dy, 0))
		inside := math.Min(math.Max(dr, dy), 0)
		return outside + inside
	}
	return 0
}

func (p *Primitive) sdfScale() float64 {
	s := math.Cbrt(math.Abs(p.Transform.det3()))
	if s < 1e-12 {
		return 1
	}
	return s
}

// Mesh is an indexed triangle mesh.
type Mesh struct {
	Vertices  []Vec3
	Triangles [][3]int
}

// SignedVolume returns the signed volume enclosed by the mesh
// (sum of a . (b x c) / 6 over all triangles). Positive for outward winding.
func (m *Mesh) SignedVolume() float64 {
	var v float64
	for _, tri := range m.Triangles {
		a := m.Vertices[tri[0]]
		b := m.Vertices[tri[1]]
		c := m.Vertices[tri[2]]
		v += a.Dot(b.Cross(c)) / 6.0
	}
	return v
}

// IsWatertight reports whether the mesh is a closed, consistently oriented
// manifold: every directed half-edge appears exactly once and its reverse
// appears exactly once (so every undirected edge has exactly two opposite
// half-edges), with no degenerate vertex-index triangles.
func (m *Mesh) IsWatertight() bool {
	if len(m.Triangles) == 0 {
		return false
	}
	type edge struct{ a, b int }
	directed := make(map[edge]int, len(m.Triangles)*3)
	for _, tri := range m.Triangles {
		if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
			return false
		}
		for i := 0; i < 3; i++ {
			a, b := tri[i], tri[(i+1)%3]
			if a < 0 || a >= len(m.Vertices) || b < 0 || b >= len(m.Vertices) {
				return false
			}
			directed[edge{a, b}]++
		}
	}
	for e, cnt := range directed {
		if cnt != 1 || directed[edge{e.b, e.a}] != 1 {
			return false
		}
	}
	return true
}

// EulerCharacteristic returns V - E + F over the referenced vertices, undirected
// edges and triangles of the mesh.
func (m *Mesh) EulerCharacteristic() int {
	verts := make(map[int]struct{}, len(m.Vertices))
	edges := make(map[[2]int]struct{}, len(m.Triangles)*3/2)
	for _, tri := range m.Triangles {
		for i := 0; i < 3; i++ {
			a, b := tri[i], tri[(i+1)%3]
			verts[a] = struct{}{}
			verts[b] = struct{}{}
			if a > b {
				a, b = b, a
			}
			edges[[2]int{a, b}] = struct{}{}
		}
	}
	return len(verts) - len(edges) + len(m.Triangles)
}

func orientMeshConsistently(m *Mesh) {
	type dirEdge struct {
		a, b int
	}
	type adjEdge struct {
		other   int
		sameDir bool
	}
	nTri := len(m.Triangles)
	directed := make(map[dirEdge][]int, nTri*3)
	for ti, t := range m.Triangles {
		for i := 0; i < 3; i++ {
			directed[dirEdge{t[i], t[(i+1)%3]}] = append(directed[dirEdge{t[i], t[(i+1)%3]}], ti)
		}
	}
	adj := make([][]adjEdge, nTri)
	for ti, t := range m.Triangles {
		for i := 0; i < 3; i++ {
			a, b := t[i], t[(i+1)%3]
			for _, other := range directed[dirEdge{b, a}] {
				if other != ti {
					adj[ti] = append(adj[ti], adjEdge{other: other, sameDir: false})
				}
			}
			for _, other := range directed[dirEdge{a, b}] {
				if other != ti {
					adj[ti] = append(adj[ti], adjEdge{other: other, sameDir: true})
				}
			}
		}
	}
	flipped := make([]bool, nTri)
	visited := make([]bool, nTri)
	for start := 0; start < nTri; start++ {
		if visited[start] {
			continue
		}
		visited[start] = true
		queue := []int{start}
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			for _, nb := range adj[cur] {
				if visited[nb.other] {
					continue
				}
				visited[nb.other] = true
				flipped[nb.other] = flipped[cur] != nb.sameDir
				queue = append(queue, nb.other)
			}
		}
	}
	for ti := 0; ti < nTri; ti++ {
		if flipped[ti] {
			t := m.Triangles[ti]
			m.Triangles[ti] = [3]int{t[0], t[2], t[1]}
		}
	}
	if m.SignedVolume() < 0 {
		for ti, t := range m.Triangles {
			m.Triangles[ti] = [3]int{t[0], t[2], t[1]}
		}
	}
}

// SDFMesh polygonizes the CSG solid's zero level set inside bounds using
// marching tetrahedra on a (res+1)^3 grid. Vertices are deduplicated by the
// grid edge they lie on so adjacent tetrahedra and cubes share them, producing
// a closed manifold. Triangle winding is oriented consistently outward.
func SDFMesh(node *CSGNode, bounds AABB, res int) *Mesh {
	if res < 2 {
		res = 2
	}
	n := res + 1
	vals := make([]float64, n*n*n)
	pos := func(i, j, k int) Vec3 {
		return Vec3{
			bounds.Min.X + (bounds.Max.X-bounds.Min.X)*float64(i)/float64(res),
			bounds.Min.Y + (bounds.Max.Y-bounds.Min.Y)*float64(j)/float64(res),
			bounds.Min.Z + (bounds.Max.Z-bounds.Min.Z)*float64(k)/float64(res),
		}
	}
	gridIndex := func(i, j, k int) int { return (k*n+j)*n + i }
	for k := 0; k < n; k++ {
		for j := 0; j < n; j++ {
			for i := 0; i < n; i++ {
				v := node.SDF(pos(i, j, k))
				if math.Abs(v) < 1e-9 {
					v = 1e-9
				}
				vals[gridIndex(i, j, k)] = v
			}
		}
	}

	mesh := &Mesh{}
	vertexForEdge := make(map[[2]int]int, 4096)
	getVertex := func(ga, gb int) int {
		if ga > gb {
			ga, gb = gb, ga
		}
		key := [2]int{ga, gb}
		if idx, ok := vertexForEdge[key]; ok {
			return idx
		}
		ai, aj, ak := ga%n, (ga/n)%n, ga/(n*n)
		bi, bj, bk := gb%n, (gb/n)%n, gb/(n*n)
		pa, pb := pos(ai, aj, ak), pos(bi, bj, bk)
		va, vb := vals[ga], vals[gb]
		t := va / (va - vb)
		p := pa.Add(pb.Sub(pa).Mul(t))
		idx := len(mesh.Vertices)
		mesh.Vertices = append(mesh.Vertices, p)
		vertexForEdge[key] = idx
		return idx
	}
	addTri := func(a, b, c int) {
		if a == b || b == c || a == c {
			return
		}
		mesh.Triangles = append(mesh.Triangles, [3]int{a, b, c})
	}

	corners := [8][3]int{
		{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
		{0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
	}
	// Kuhn subdivision of a cube into 6 tetrahedra sharing diagonal 0-7.
	tets := [6][4]int{
		{0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
		{0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7},
	}

	for k := 0; k < res; k++ {
		for j := 0; j < res; j++ {
			for i := 0; i < res; i++ {
				var g [8]int
				for c := 0; c < 8; c++ {
					g[c] = gridIndex(i+corners[c][0], j+corners[c][1], k+corners[c][2])
				}
				for _, tet := range tets {
					var inside [4]int
					var outside [4]int
					ni, no := 0, 0
					for _, ci := range tet {
						if vals[g[ci]] < 0 {
							inside[ni] = ci
							ni++
						} else {
							outside[no] = ci
							no++
						}
					}
					switch ni {
					case 1:
						a := inside[0]
						b, c, d := outside[0], outside[1], outside[2]
						addTri(getVertex(g[a], g[b]), getVertex(g[a], g[c]), getVertex(g[a], g[d]))
					case 3:
						d := outside[0]
						a, b, c := inside[0], inside[1], inside[2]
						addTri(getVertex(g[d], g[a]), getVertex(g[d], g[b]), getVertex(g[d], g[c]))
					case 2:
						a, b := inside[0], inside[1]
						c, d := outside[0], outside[1]
						vAC := getVertex(g[a], g[c])
						vAD := getVertex(g[a], g[d])
						vBD := getVertex(g[b], g[d])
						vBC := getVertex(g[b], g[c])
						addTri(vAC, vAD, vBD)
						addTri(vAC, vBD, vBC)
					}
				}
			}
		}
	}

	// Orient the closed surface consistently using triangle adjacency, then
	// flip everything if the signed volume is negative so normals point outward.
	orientMeshConsistently(mesh)
	return mesh
}

// EncodeOBJ serializes the mesh as Wavefront OBJ text (1-based face indices).
func (m *Mesh) EncodeOBJ() []byte {
	var sb strings.Builder
	sb.WriteString("# csg3d mesh\n")
	for _, v := range m.Vertices {
		fmt.Fprintf(&sb, "v %.6f %.6f %.6f\n", v.X, v.Y, v.Z)
	}
	for _, t := range m.Triangles {
		fmt.Fprintf(&sb, "f %d %d %d\n", t[0]+1, t[1]+1, t[2]+1)
	}
	return []byte(sb.String())
}

func (m *Mesh) WriteOBJ(path string) error {
	return os.WriteFile(path, m.EncodeOBJ(), 0o644)
}

// EncodeSTL serializes the mesh as binary STL (80-byte header, uint32 count,
// 50 bytes per triangle: normal, 3 vertices, uint16 attribute byte count).
func (m *Mesh) EncodeSTL() []byte {
	buf := make([]byte, 80+4+50*len(m.Triangles))
	copy(buf[0:80], "csg3d binary STL")
	binary.LittleEndian.PutUint32(buf[80:84], uint32(len(m.Triangles)))
	off := 84
	for _, t := range m.Triangles {
		a := m.Vertices[t[0]]
		b := m.Vertices[t[1]]
		c := m.Vertices[t[2]]
		n := b.Sub(a).Cross(c.Sub(a)).Normalize()
		vals := []float64{
			n.X, n.Y, n.Z,
			a.X, a.Y, a.Z,
			b.X, b.Y, b.Z,
			c.X, c.Y, c.Z,
		}
		for _, v := range vals {
			binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(float32(v)))
			off += 4
		}
		off += 2 // attribute byte count = 0
	}
	return buf
}

func (m *Mesh) WriteSTL(path string) error {
	return os.WriteFile(path, m.EncodeSTL(), 0o644)
}
''',
}

_T1_HIDDEN = r'''package csg3d

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/binary"
	"io"
	"math"
	"strconv"
	"strings"
	"testing"
)

func vecNear(a, b Vec3, tol float64) bool {
	return math.Abs(a.X-b.X) <= tol && math.Abs(a.Y-b.Y) <= tol && math.Abs(a.Z-b.Z) <= tol
}

func lcgNext(state *uint64) float64 {
	*state = *state*6364136223846793005 + 1442695040888963407
	return float64(*state>>11) / float64(uint64(1)<<53)
}

func TestHidden_csg_hollow_shell(t *testing.T) {
	glass := DiffuseMat(V(0.2, 0.8, 0.9))
	innerMat := DiffuseMat(V(1.0, 0.2, 0.2))
	outer := NewSphere(2.0, Identity(), glass)
	inner := NewSphere(1.0, Identity(), innerMat)
	node := Difference(Leaf(outer), Leaf(inner))

	ray := Ray{Origin: V(-5, 0, 0), Dir: V(1, 0, 0)}
	want := []struct {
		t      float64
		n      Vec3
		mat    *Material
		inside bool
	}{
		{3.0, V(-1, 0, 0), glass, false},
		{4.0, V(1, 0, 0), innerMat, true},
		{6.0, V(-1, 0, 0), innerMat, false},
		{7.0, V(1, 0, 0), glass, true},
	}
	tmin := 0.0
	for i, w := range want {
		h, ok := TraceCSG(node, ray, tmin, 1e9)
		if !ok {
			t.Fatalf("hit %d: expected hit at t=%.4f, got miss", i, w.t)
		}
		if math.Abs(h.T-w.t) > 1e-6 {
			t.Fatalf("hit %d: T=%.9f want %.9f", i, h.T, w.t)
		}
		if !vecNear(h.Normal, w.n, 1e-6) {
			t.Fatalf("hit %d: normal=%v want %v", i, h.Normal, w.n)
		}
		if h.Material != w.mat {
			t.Fatalf("hit %d: wrong material (expected %p got %p)", i, w.mat, h.Material)
		}
		if h.Inside != w.inside {
			t.Fatalf("hit %d: Inside=%v want %v", i, h.Inside, w.inside)
		}
		if !vecNear(h.Point, ray.At(w.t), 1e-6) {
			t.Fatalf("hit %d: point=%v want %v", i, h.Point, ray.At(w.t))
		}
		tmin = h.T + 1e-4
	}
	if _, ok := TraceCSG(node, ray, 7.0+1e-4, 1e9); ok {
		t.Fatalf("expected no hits beyond the outer shell exit")
	}

	// Same shell along +Y (tests symmetry and general orientation).
	rayY := Ray{Origin: V(0, -5, 0), Dir: V(0, 1, 0)}
	expectedY := []float64{3, 4, 6, 7}
	tmin = 0
	for i, wantT := range expectedY {
		h, ok := TraceCSG(node, rayY, tmin, 1e9)
		if !ok || math.Abs(h.T-wantT) > 1e-6 {
			t.Fatalf("Y hit %d: got (%.6f, %v) want %.6f", i, h.T, ok, wantT)
		}
		tmin = h.T + 1e-4
	}

	// Partial difference: B pokes out through the right side of A.
	// A: sphere r=2 at origin; B: sphere r=1 at (1.5,0,0).
	// Along +X through y=0: A spans x in [-2,2]; B spans x in [0.5,2.5].
	// A\B along this ray has two boundaries: t=3 (A entry, normal -X) and
	// t=5.5 (B surface, flipped normal +X, Inside=true at exit from solid).
	// Wait: B's entry at x=0.5 has B-outward normal (-1,0,0); flipped -> (+1,0,0).
	dentNode := Difference(Leaf(NewSphere(2, Identity(), glass)), Leaf(NewSphere(1.0, Translate(1.5, 0, 0), innerMat)))
	h1, ok1 := TraceCSG(dentNode, ray, 0, 1e9)
	if !ok1 || math.Abs(h1.T-3.0) > 1e-6 || !vecNear(h1.Normal, V(-1, 0, 0), 1e-6) || h1.Inside {
		t.Fatalf("dent first hit wrong: %+v ok=%v", h1, ok1)
	}
	h2, ok2 := TraceCSG(dentNode, ray, h1.T+1e-4, 1e9)
	if !ok2 || math.Abs(h2.T-5.5) > 1e-6 || !vecNear(h2.Normal, V(1, 0, 0), 1e-6) || !h2.Inside {
		t.Fatalf("dent second hit wrong: %+v ok=%v", h2, ok2)
	}
	if h2.Material != innerMat {
		t.Fatalf("dent second hit should use B material")
	}
	if _, ok := TraceCSG(dentNode, ray, h2.T+1e-4, 1e9); ok {
		t.Fatalf("dent: expected no further hits along +X")
	}
}

func TestHidden_csg_boolean_transforms(t *testing.T) {
	// Matrix composition and inverse-transpose normal matrix.
	m := Translate(1, 2, 3).Mul(RotateY(math.Pi / 2))
	if got := m.TransformPoint(V(1, 0, 0)); !vecNear(got, V(1, 2, 2), 1e-9) {
		t.Fatalf("TransformPoint composition: got %v want (1,2,2)", got)
	}
	comp := Translate(0.7, -1.2, 2.4).Mul(RotateZ(0.7)).Mul(RotateX(-0.4)).Mul(Scale(2.0, 0.5, 1.5))
	p := V(0.3, -0.8, 1.1)
	if back := comp.Inverse().TransformPoint(comp.TransformPoint(p)); !vecNear(back, p, 1e-9) {
		t.Fatalf("Inverse round trip: got %v want %v", back, p)
	}
	// Non-uniform scale normal matrix: local normal (1,0,0) under Scale(2,1,0.5)
	// must map to (0.5,0,0) normalized = (1,0,0); use an oblique normal instead.
	rot := RotateY(0.7)
	nm := rot.Mul(Scale(2, 1, 0.5)).NormalMatrix()
	ln := V(1, 2, -1).Normalize()
	gotN := nm.MulVec(ln).Normalize()
	wantN := rot.TransformDir(V(ln.X/2, ln.Y/1, ln.Z/0.5)).Normalize()
	if !vecNear(gotN, wantN, 1e-9) {
		t.Fatalf("NormalMatrix: got %v want %v", gotN, wantN)
	}

	mat := DiffuseMat(V(0.5, 0.5, 0.5))

	// Ellipsoid from non-uniform scale: sphere r=1 scaled (2,1,1).
	ell := NewSphere(1.0, Scale(2, 1, 1), mat)
	ray := Ray{Origin: V(5, 0.5, 0), Dir: V(-1, 0, 0)}
	h, ok := TraceCSG(Leaf(ell), ray, 0, 1e9)
	if !ok {
		t.Fatalf("ellipsoid: miss")
	}
	wantX := 2.0 * math.Sqrt(1.0-0.25)
	wantT := 5.0 - wantX
	if math.Abs(h.T-wantT) > 1e-6 {
		t.Fatalf("ellipsoid T=%.9f want %.9f", h.T, wantT)
	}
	// gradient of (x/2)^2 + y^2 + z^2 at hit point
	wantNormal := V(wantX/4.0, 0.5, 0).Normalize()
	if !vecNear(h.Normal, wantNormal, 1e-6) {
		t.Fatalf("ellipsoid normal=%v want %v (did you transform normals with inv-transpose?)", h.Normal, wantNormal)
	}
	if math.Abs(h.Normal.Length()-1.0) > 1e-9 {
		t.Fatalf("ellipsoid normal not unit length: %v", h.Normal.Length())
	}

	// Intersection of two spheres: lens along +X.
	mA := DiffuseMat(V(1, 0, 0))
	mB := DiffuseMat(V(0, 1, 0))
	sA := NewSphere(2, Identity(), mA)
	sB := NewSphere(2, Translate(1, 0, 0), mB)
	inter := Intersection(Leaf(sA), Leaf(sB))
	rx := Ray{Origin: V(-5, 0, 0), Dir: V(1, 0, 0)}
	hi, ok := TraceCSG(inter, rx, 0, 1e9)
	if !ok || math.Abs(hi.T-4.0) > 1e-6 || !vecNear(hi.Normal, V(-1, 0, 0), 1e-6) || hi.Material != mB || hi.Inside {
		t.Fatalf("intersection entry wrong: %+v ok=%v", hi, ok)
	}
	hi2, ok := TraceCSG(inter, rx, hi.T+1e-4, 1e9)
	if !ok || math.Abs(hi2.T-7.0) > 1e-6 || !vecNear(hi2.Normal, V(1, 0, 0), 1e-6) || hi2.Material != mA || !hi2.Inside {
		t.Fatalf("intersection exit wrong: %+v ok=%v", hi2, ok)
	}

	// Union of the same two spheres: single span [t=3 .. t=8].
	uni := Union(Leaf(sA), Leaf(sB))
	hu, ok := TraceCSG(uni, rx, 0, 1e9)
	if !ok || math.Abs(hu.T-3.0) > 1e-6 || hu.Material != mA || hu.Inside {
		t.Fatalf("union entry wrong: %+v ok=%v", hu, ok)
	}
	hu2, ok := TraceCSG(uni, rx, hu.T+1e-4, 1e9)
	if !ok || math.Abs(hu2.T-8.0) > 1e-6 || hu2.Material != mB || !hu2.Inside {
		t.Fatalf("union exit wrong (expected exit at t=8 normal +X from B): %+v ok=%v", hu2, ok)
	}
	if _, ok := TraceCSG(uni, rx, hu2.T+1e-4, 1e9); ok {
		t.Fatalf("union: expected no more hits after exit")
	}

	// Rotated box: hit point must lie on the transformed box surface and normal must be
	// the inverse-transpose transformed local face normal.
	boxM := Translate(1, 2, 3).Mul(RotateY(0.7)).Mul(RotateX(0.3))
	box := NewBox(V(1.0, 0.5, 2.0), boxM, mat)
	// local ray from above-center along -Y
	localO := V(0.2, 5, -0.3)
	localD := V(0, -1, 0)
	wr := Ray{Origin: boxM.TransformPoint(localO), Dir: boxM.TransformDir(localD).Normalize()}
	hb, ok := TraceCSG(Leaf(box), wr, 0, 1e9)
	if !ok {
		t.Fatalf("rotated box: miss")
	}
	localHit := box.InvTransform.TransformPoint(hb.Point)
	if math.Abs(localHit.Y-0.5) > 1e-6 || math.Abs(localHit.X-0.2) > 1e-6 || math.Abs(localHit.Z-(-0.3)) > 1e-6 {
		t.Fatalf("rotated box local hit wrong: %v", localHit)
	}
	wantBoxN := box.NormalMat.MulVec(V(0, 1, 0)).Normalize()
	if !vecNear(hb.Normal, wantBoxN, 1e-6) {
		t.Fatalf("rotated box normal=%v want %v", hb.Normal, wantBoxN)
	}

	// Cylinder cap and side normals.
	cyl := NewCylinder(1.0, 2.0, Identity(), mat)
	cyRay := Ray{Origin: V(0, 5, 0), Dir: V(0, -1, 0)}
	hc, ok := TraceCSG(Leaf(cyl), cyRay, 0, 1e9)
	if !ok || math.Abs(hc.T-3.0) > 1e-6 || !vecNear(hc.Normal, V(0, 1, 0), 1e-6) {
		t.Fatalf("cylinder cap entry wrong: %+v ok=%v", hc, ok)
	}
	hc2, ok := TraceCSG(Leaf(cyl), cyRay, hc.T+1e-4, 1e9)
	if !ok || math.Abs(hc2.T-7.0) > 1e-6 || !vecNear(hc2.Normal, V(0, -1, 0), 1e-6) || !hc2.Inside {
		t.Fatalf("cylinder cap exit wrong: %+v ok=%v", hc2, ok)
	}
	sideRay := Ray{Origin: V(0, 0.5, 5), Dir: V(0, 0, -1)}
	hs, ok := TraceCSG(Leaf(cyl), sideRay, 0, 1e9)
	if !ok || math.Abs(hs.T-4.0) > 1e-6 || !vecNear(hs.Normal, V(0, 0, 1), 1e-6) {
		t.Fatalf("cylinder side entry wrong: %+v ok=%v", hs, ok)
	}
	hs2, ok := TraceCSG(Leaf(cyl), sideRay, hs.T+1e-4, 1e9)
	if !ok || math.Abs(hs2.T-6.0) > 1e-6 || !vecNear(hs2.Normal, V(0, 0, -1), 1e-6) || !hs2.Inside {
		t.Fatalf("cylinder side exit wrong: %+v ok=%v", hs2, ok)
	}
}

func TestHidden_ray_aabb_slab(t *testing.T) {
	box := AABB{Min: V(0, 0, 0), Max: V(1, 2, 3)}

	// Axis-aligned rays with zero direction components.
	axisCases := []struct {
		o, d    Vec3
		t0, t1  float64
		wantHit bool
	}{
		{V(-1, 0.5, 0.5), V(1, 0, 0), 1, 2, true},
		{V(2, 1, 1), V(-1, 0, 0), 1, 2, true},
		{V(0.5, -1, 0.5), V(0, 1, 0), 1, 3, true},
		{V(0.5, 0.5, -1), V(0, 0, 1), 1, 4, true},
		{V(0.5, 3, 0.5), V(0, -1, 0), 1, 3, true},
		{V(0, 0.5, 0.5), V(1, 0, 0), 0, 1, true},   // origin on boundary
		{V(1, 1, 4), V(0, 0, -1), 1, 4, true},      // origin above box on z axis
		{V(-1, 2.5, 0.5), V(1, 0, 0), 0, 0, false}, // parallel outside y slab
		{V(-0.5, 1, 1), V(0, 1, 0), 0, 0, false},   // parallel outside x slab
		{V(2, 1, 1), V(1, 0, 0), 0, 0, false},      // pointing away
		{V(2, 3, 4), V(-1, -1, -1), 1, 2, true},    // negative diagonal
	}
	for i, c := range axisCases {
		ray := Ray{Origin: c.o, Dir: c.d}
		t0, t1, ok := box.Intersect(ray, ray.InvDir(), 0, 1e9)
		if ok != c.wantHit {
			t.Fatalf("case %d: hit=%v want %v (o=%v d=%v)", i, ok, c.wantHit, c.o, c.d)
		}
		if !ok {
			continue
		}
		if math.Abs(t0-c.t0) > 1e-9 || math.Abs(t1-c.t1) > 1e-9 {
			t.Fatalf("case %d: interval [%.9f, %.9f] want [%.9f, %.9f]", i, t0, t1, c.t0, c.t1)
		}
	}

	// Zero direction completely inside the box: no constraint, caller interval returned.
	t0, t1, ok := box.Intersect(Ray{Origin: V(0.5, 1, 1), Dir: V(0, 0, 0)}, V(0, 0, 0), 2, 50)
	if !ok || t0 != 2 || t1 != 50 {
		t.Fatalf("zero-dir inside: got (%v, %v, %v)", t0, t1, ok)
	}
	if _, _, ok := box.Intersect(Ray{Origin: V(2, 1, 1), Dir: V(0, 0, 0)}, V(0, 0, 0), 0, 50); ok {
		t.Fatalf("zero-dir outside should miss")
	}

	// IntersectRay convenience should agree.
	ray := Ray{Origin: V(-1, 0.5, 0.5), Dir: V(1, 0, 0)}
	t0, t1, ok = box.IntersectRay(ray, 0, 1e9)
	if !ok || math.Abs(t0-1) > 1e-9 || math.Abs(t1-2) > 1e-9 {
		t.Fatalf("IntersectRay mismatch: %v %v %v", t0, t1, ok)
	}

	// Primitive inside hits.
	sph := NewSphere(2, Identity(), nil)
	h, ok := TraceCSG(Leaf(sph), Ray{Origin: V(0, 0, 0), Dir: V(1, 0, 0)}, 0, 1e9)
	if !ok || math.Abs(h.T-2.0) > 1e-6 || !vecNear(h.Normal, V(1, 0, 0), 1e-6) || !h.Inside {
		t.Fatalf("sphere inside exit wrong: %+v ok=%v", h, ok)
	}
	bx := NewBox(V(1, 2, 3), Identity(), nil)
	hb, ok := TraceCSG(Leaf(bx), Ray{Origin: V(0, 0, 0), Dir: V(0, 1, 0)}, 0, 1e9)
	if !ok || math.Abs(hb.T-2.0) > 1e-6 || !vecNear(hb.Normal, V(0, 1, 0), 1e-6) || !hb.Inside {
		t.Fatalf("box inside exit wrong: %+v ok=%v", hb, ok)
	}
	cy := NewCylinder(1, 2, Identity(), nil)
	hcy, ok := TraceCSG(Leaf(cy), Ray{Origin: V(0, 0, 0), Dir: V(1, 0, 0)}, 0, 1e9)
	if !ok || math.Abs(hcy.T-1.0) > 1e-6 || !vecNear(hcy.Normal, V(1, 0, 0), 1e-6) || !hcy.Inside {
		t.Fatalf("cylinder inside exit wrong: %+v ok=%v", hcy, ok)
	}
}

func bvhTestScene() []*Primitive {
	prims := make([]*Primitive, 0, 400)
	state := uint64(0x123456789abcdef)
	for i := 0; i < 400; i++ {
		gx := i % 10
		gy := (i / 10) % 10
		gz := i / 100
		cx := float64(gx)*3.0 - 13.5
		cy := float64(gy)*3.0 - 13.5
		cz := float64(gz)*3.0 - 4.5
		angle := lcgNext(&state) * 6.283185307179586
		m := Translate(cx, cy, cz).Mul(RotateY(angle)).Mul(RotateX(angle * 0.3))
		mat := DiffuseMat(V(0.5+0.4*float64(i%3)/2, 0.6, 0.7))
		var p *Primitive
		switch i % 3 {
		case 0:
			p = NewSphere(0.7, m, mat)
		case 1:
			p = NewBox(V(0.6, 0.5, 0.55), m, mat)
		default:
			p = NewCylinder(0.55, 0.5, m, mat)
		}
		prims = append(prims, p)
	}
	return prims
}

func bvhTestRays() []Ray {
	rays := make([]Ray, 0, 1100)
	state := uint64(0xfeedfacecafebeef)
	for i := 0; i < 1000; i++ {
		u := lcgNext(&state)*2 - 1
		phi := lcgNext(&state) * 6.283185307179586
		s := math.Sqrt(math.Max(0, 1-u*u))
		o := V(26*s*math.Cos(phi), 26*u, 26*s*math.Sin(phi))
		tx := (lcgNext(&state)*2 - 1) * 11
		ty := (lcgNext(&state)*2 - 1) * 11
		tz := (lcgNext(&state)*2 - 1) * 11
		dir := V(tx, ty, tz).Sub(o).Normalize()
		rays = append(rays, Ray{Origin: o, Dir: dir})
	}
	axisDirs := []Vec3{V(1, 0, 0), V(-1, 0, 0), V(0, 1, 0), V(0, -1, 0), V(0, 0, 1), V(0, 0, -1)}
	for i := 0; i < 100; i++ {
		d := axisDirs[i%len(axisDirs)]
		tx := float64((i*7)%10)*3.0 - 13.5
		ty := float64((i*3)%10)*3.0 - 13.5
		tz := float64((i*5)%4)*3.0 - 4.5
		target := V(tx, ty, tz)
		o := target.Sub(d.Mul(22))
		rays = append(rays, Ray{Origin: o, Dir: d})
	}
	return rays
}

func bruteForceHit(prims []*Primitive, ray Ray) (Hit, bool) {
	var best Hit
	bestT := math.Inf(1)
	found := false
	for _, p := range prims {
		if h, ok := IntersectPrimitive(p, ray, 0, bestT); ok {
			if !found || h.T < bestT {
				best = h
				bestT = h.T
				found = true
			}
		}
	}
	return best, found
}

func TestHidden_bvh_equivalence(t *testing.T) {
	prims := bvhTestScene()
	rays := bvhTestRays()
	bvh := BuildBVH(prims)
	if bvh.Len() == 0 {
		t.Fatalf("BuildBVH returned an empty tree")
	}
	hits := 0
	for ri, ray := range rays {
		want, wantOK := bruteForceHit(prims, ray)
		got, gotOK := bvh.Intersect(ray, 0, 1e9)
		if wantOK != gotOK {
			t.Fatalf("ray %d: hit mismatch: brute=%v bvh=%v", ri, wantOK, gotOK)
		}
		if !wantOK {
			continue
		}
		hits++
		if math.Abs(got.T-want.T) > 1e-7 {
			t.Fatalf("ray %d: T mismatch brute=%.9f bvh=%.9f", ri, want.T, got.T)
		}
		if got.Material != want.Material {
			t.Fatalf("ray %d: material mismatch", ri)
		}
		if got.Inside != want.Inside {
			t.Fatalf("ray %d: Inside mismatch brute=%v bvh=%v", ri, want.Inside, got.Inside)
		}
		if !vecNear(got.Point, want.Point, 1e-6) || !vecNear(got.Normal, want.Normal, 1e-6) {
			t.Fatalf("ray %d: point/normal mismatch brute=(%v,%v) bvh=(%v,%v)", ri, want.Point, want.Normal, got.Point, got.Normal)
		}
	}
	if hits < 150 {
		t.Fatalf("test scene too sparse: only %d/1100 rays hit (expected >150)", hits)
	}
}

func TestHidden_bvh_visits(t *testing.T) {
	prims := bvhTestScene()
	rays := bvhTestRays()
	bvh := BuildBVH(prims)
	n := bvh.Len()
	if n < 2*len(prims)-1 {
		t.Fatalf("BVH is not a proper binary tree: %d nodes for %d primitives (need >= %d)", n, len(prims), 2*len(prims)-1)
	}
	if n > 4*len(prims) {
		t.Fatalf("BVH has too many nodes: %d for %d primitives", n, len(prims))
	}
	totalVisits := 0
	considered := 0
	for _, ray := range rays {
		_, _, visits := bvh.IntersectWithStats(ray, 0, 1e9)
		totalVisits += visits
		considered++
		if visits > n {
			t.Fatalf("visits=%d exceeds node count=%d", visits, n)
		}
	}
	avg := float64(totalVisits) / float64(considered)
	ratio := avg / float64(n)
	t.Logf("BVH nodes=%d avg_visits=%.1f ratio=%.3f", n, avg, ratio)
	if ratio >= 0.15 {
		t.Fatalf("BVH traversal visits %.1f nodes on average (%.1f%% of %d nodes); expected < 15%%", avg, ratio*100, n)
	}
	if avg < 1 {
		t.Fatalf("BVH visited %.2f nodes on average, impossible", avg)
	}
	// Axis-aligned rays on a regular grid should also stay well below the budget.
	axisAvg := 0.0
	axisDirs := []Vec3{V(1, 0, 0), V(0, -1, 0), V(0, 0, 1)}
	for i := 0; i < 60; i++ {
		d := axisDirs[i%len(axisDirs)]
		target := V(float64((i*7)%10)*3-13.5, float64((i*3)%10)*3-13.5, float64((i*5)%4)*3-4.5)
		ray := Ray{Origin: target.Sub(d.Mul(22)), Dir: d}
		_, _, v := bvh.IntersectWithStats(ray, 0, 1e9)
		axisAvg += float64(v)
	}
	axisAvg /= 60.0
	if axisAvg/float64(n) >= 0.25 {
		t.Fatalf("axis-aligned rays visit %.1f nodes on average (%.1f%% of %d)", axisAvg, axisAvg/float64(n)*100, n)
	}
}

func TestHidden_optics_snell_tir(t *testing.T) {
	// Schlick Fresnel scalar & vector.
	if got := FresnelSchlickCos(1.0, 0.04); math.Abs(got-0.04) > 1e-12 {
		t.Fatalf("FresnelSchlickCos(1)=%v want 0.04", got)
	}
	if got := FresnelSchlickCos(0.0, 0.04); math.Abs(got-1.0) > 1e-12 {
		t.Fatalf("FresnelSchlickCos(0)=%v want 1.0", got)
	}
	wantHalf := 0.04 + 0.96*math.Pow(0.5, 5)
	if got := FresnelSchlickCos(0.5, 0.04); math.Abs(got-wantHalf) > 1e-12 {
		t.Fatalf("FresnelSchlickCos(0.5)=%.12f want %.12f", got, wantHalf)
	}
	fv := FresnelSchlick(0.5, V(0.04, 0.2, 0.9))
	if math.Abs(fv.X-0.04-0.96*0.03125) > 1e-12 || math.Abs(fv.Y-0.2-0.8*0.03125) > 1e-12 || math.Abs(fv.Z-0.9-0.1*0.03125) > 1e-12 {
		t.Fatalf("FresnelSchlick vector wrong: %v", fv)
	}
	if f0 := FresnelF0(GlassMat(1.5, Vec3{})); !vecNear(f0, V(0.04, 0.04, 0.04), 1e-12) {
		t.Fatalf("Glass FresnelF0=%v want 0.04", f0)
	}
	if f0 := FresnelF0(MetalMat(V(0.9, 0.5, 0.2), 0.2)); !vecNear(f0, V(0.9, 0.5, 0.2), 1e-12) {
		t.Fatalf("Metal FresnelF0=%v want albedo", f0)
	}
	if f0 := FresnelF0(DiffuseMat(V(1, 1, 1))); !vecNear(f0, V(0.04, 0.04, 0.04), 1e-12) {
		t.Fatalf("Dielectric FresnelF0=%v want 0.04", f0)
	}

	// Normal-incidence refraction.
	if tr, ok := Refract(V(0, 0, -1), V(0, 0, 1), 1.0/1.5); !ok || !vecNear(tr, V(0, 0, -1), 1e-9) {
		t.Fatalf("normal refraction: T=%v ok=%v", tr, ok)
	}
	// Entry at 30 degrees air->glass (eta=1/1.5): sin(theta_t)=sin30/1.5=1/3.
	i30 := V(0.5, 0, -math.Sqrt(3)/2)
	tr, ok := Refract(i30, V(0, 0, 1), 1.0/1.5)
	wantT := V(1.0/3.0, 0, -math.Sqrt(1.0-1.0/9.0))
	if !ok || !vecNear(tr, wantT, 1e-9) {
		t.Fatalf("entry refraction: T=%v ok=%v want %v", tr, ok, wantT)
	}
	// Exit glass->air at 30 degrees (eta=1.5): sin(theta_t)=0.75.
	tr, ok = Refract(i30, V(0, 0, 1), 1.5)
	wantExit := V(0.75, 0, -math.Sqrt(1.0-0.75*0.75))
	if !ok || !vecNear(tr, wantExit, 1e-9) {
		t.Fatalf("exit refraction: T=%v ok=%v want %v", tr, ok, wantExit)
	}
	// Total internal reflection: glass->air at 60 degrees (sin_t = 1.5*sin60 = 1.299 > 1).
	i60 := V(math.Sqrt(3)/2, 0, -0.5)
	if _, ok := Refract(i60, V(0, 0, 1), 1.5); ok {
		t.Fatalf("expected total internal reflection to fail at 60 degrees")
	}
	// Just below critical angle (theta_c = asin(1/1.5) ~ 41.81 deg): 40 degrees transmits.
	theta := 40.0 * math.Pi / 180.0
	i40 := V(math.Sin(theta), 0, -math.Cos(theta))
	if _, ok := Refract(i40, V(0, 0, 1), 1.5); !ok {
		t.Fatalf("expected transmission at 40 degrees (below critical angle)")
	}
	// Reflected direction.
	r := ReflectDir(V(0.5, 0, -math.Sqrt(3)/2), V(0, 0, 1))
	if !vecNear(r, V(0.5, 0, math.Sqrt(3)/2), 1e-9) {
		t.Fatalf("ReflectDir=%v", r)
	}
	// Beer-Lambert.
	bl := BeerLambert(V(0.5, 1, 2), 1.0)
	if math.Abs(bl.X-math.Exp(-0.5)) > 1e-12 || math.Abs(bl.Y-math.Exp(-1)) > 1e-12 || math.Abs(bl.Z-math.Exp(-2)) > 1e-12 {
		t.Fatalf("BeerLambert=%v", bl)
	}
	if ones := BeerLambert(V(3, 3, 3), 0); !vecNear(ones, V(1, 1, 1), 1e-12) {
		t.Fatalf("BeerLambert distance 0 = %v", ones)
	}
}

func TestHidden_energy_bounds(t *testing.T) {
	// Pure glass sphere against a white background: energy must not be created.
	glassScene := &Scene{
		Root:       Leaf(NewSphere(1.0, Identity(), GlassMat(1.5, Vec3{}))),
		Background: V(1, 1, 1),
	}
	rd := DefaultRenderer(8)
	cam := Camera{Position: V(0, 0, -3), Target: V(0, 0, 0), Up: V(0, 1, 0), FOVY: 20}
	img := rd.Render(glassScene, cam, 1, 1)
	c := img.At(0, 0)
	if math.IsNaN(c.X) || math.IsNaN(c.Y) || math.IsNaN(c.Z) || math.IsInf(c.X, 0) || math.IsInf(c.Y, 0) || math.IsInf(c.Z, 0) {
		t.Fatalf("glass render produced non-finite radiance: %v", c)
	}
	if c.X < 0 || c.Y < 0 || c.Z < 0 {
		t.Fatalf("glass render produced negative radiance: %v", c)
	}
	// Two air/glass interfaces at normal incidence transmit ~0.92 plus reflected
	// multiple bounces; total energy must stay within [0.75, 1.001].
	if c.X > 1.001 || c.X < 0.75 {
		t.Fatalf("glass radiance out of energy bounds: %v (expected ~0.85..1.0)", c)
	}
	if math.Abs(c.X-c.Y) > 1e-9 || math.Abs(c.Y-c.Z) > 1e-9 {
		t.Fatalf("clear glass should preserve neutrality: %v", c)
	}

	// Absorbing glass: radiance must drop sharply.
	absScene := &Scene{
		Root:       Leaf(NewSphere(1.0, Identity(), GlassMat(1.5, V(2, 2, 2)))),
		Background: V(1, 1, 1),
	}
	img2 := rd.Render(absScene, cam, 1, 1)
	a := img2.At(0, 0)
	if a.X < 0 || a.X > 0.5 {
		t.Fatalf("absorbing glass radiance should be strongly attenuated, got %v", a)
	}
	if a.X > c.X {
		t.Fatalf("absorbing glass cannot be brighter than clear glass: %v > %v", a, c)
	}

	// Off-center rays through a glass sphere stay bounded and finite.
	cam2 := Camera{Position: V(0, 0, -3), Target: V(0, 0, 0), Up: V(0, 1, 0), FOVY: 50}
	img3 := rd.Render(glassScene, cam2, 5, 5)
	for _, p := range img3.Pix {
		if math.IsNaN(p.X) || math.IsNaN(p.Y) || math.IsNaN(p.Z) || math.IsInf(p.X, 0) {
			t.Fatalf("non-finite pixel in glass render: %v", p)
		}
		if p.X < -1e-9 || p.X > 1.001 {
			t.Fatalf("pixel radiance violates energy bound: %v", p)
		}
	}

	// Depth limit must terminate transport with finite, non-negative output.
	rd0 := DefaultRenderer(0)
	img4 := rd0.Render(glassScene, cam, 1, 1)
	z := img4.At(0, 0)
	if math.IsNaN(z.X) || z.X < 0 || z.X > 1.001 {
		t.Fatalf("MaxDepth=0 radiance invalid: %v", z)
	}

	// Metal/dielectric diffuse scene with a light: finite, non-negative, no NaN.
	litScene := &Scene{
		Root: Union(
			Leaf(NewSphere(1, Translate(0, 1, 0), DiffuseMat(V(0.8, 0.2, 0.2)))),
			Leaf(NewSphere(0.5, Translate(1.5, 0.5, 0.5), MetalMat(V(0.9, 0.9, 0.9), 0.1))),
		),
		Background: V(0.1, 0.1, 0.2),
		Lights:     []Light{{Position: V(3, 5, 2), Color: V(1, 1, 1), Intensity: 20}},
		Ambient:    V(0.05, 0.05, 0.05),
	}
	cam3 := Camera{Position: V(0, 2, 6), Target: V(0.3, 1, 0), Up: V(0, 1, 0), FOVY: 45}
	img5 := rd.Render(litScene, cam3, 8, 6)
	maxC := 0.0
	for _, p := range img5.Pix {
		for _, v := range []float64{p.X, p.Y, p.Z} {
			if math.IsNaN(v) || math.IsInf(v, 0) || v < -1e-9 {
				t.Fatalf("lit render invalid pixel %v", p)
			}
			if v > maxC {
				maxC = v
			}
		}
	}
	if maxC < 0.05 {
		t.Fatalf("lit render is entirely dark (max radiance %.4f)", maxC)
	}
}

func TestHidden_shadow_bias(t *testing.T) {
	mat := DiffuseMat(V(0.7, 0.7, 0.7))
	ground := NewBox(V(10, 0.05, 10), Translate(0, -0.05, 0), mat)
	sphere := NewSphere(1.0, Translate(0, 1.0, 0), mat)
	scene := &Scene{Root: Union(Leaf(ground), Leaf(sphere)), Ambient: V(0.1, 0.1, 0.1)}
	rd := DefaultRenderer(2)
	lightPos := V(0, 10, 0)

	// Numerically on the ground surface (slightly behind it): must not self-shadow.
	if rd.InShadow(scene, V(3, -1e-8, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("shadow acne: point on ground self-shadows without an occluder")
	}
	// Same for a point numerically on the sphere top facing the light.
	if rd.InShadow(scene, V(0, 2.0-1e-8, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("shadow acne: point on sphere top self-shadows")
	}
	// Directly under the sphere: must be shadowed (bias must not detach contact shadows).
	if !rd.InShadow(scene, V(0, 0, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("peter-panning: ground contact point under the sphere is not shadowed")
	}
	if !rd.InShadow(scene, V(0.4, 0, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("peter-panning: ground point at x=0.4 under sphere should be shadowed")
	}
	// Well outside the shadow: must be lit.
	if rd.InShadow(scene, V(3, 0, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("far ground point falsely reported in shadow")
	}
	if rd.InShadow(scene, V(1.2, 0, 0), V(0, 1, 0), lightPos) {
		t.Fatalf("ground point x=1.2 just outside sphere shadow is falsely shadowed")
	}
	// Oblique light: compare against the analytic ray-sphere occlusion test.
	wantBlocked := func(p, light Vec3) bool {
		// analytic ray-sphere test against center (0,1,0), r=1
		d := light.Sub(p)
		dist := d.Length()
		L := d.Div(dist)
		oc := V(0, 1, 0).Sub(p)
		tca := oc.Dot(L)
		if tca < 0 {
			return false
		}
		d2 := oc.LengthSq() - tca*tca
		if d2 > 1.0 {
			return false
		}
		thc := math.Sqrt(1.0 - d2)
		t0 := tca - thc
		return t0 > 1e-9 && t0 < dist
	}
	testPoints := []struct {
		p, l Vec3
	}{
		{V(-3, 0, 0), V(3, 3.5, 0)},
		{V(2, 0, 0), V(-3, 3.5, 0)},
		{V(2.4, 0, 0), V(-3, 3.5, 0)},
		{V(0.5, 0, 0), V(0, 10, 0)},
		{V(-1.5, 0, 0), V(-4, 5, 0)},
		{V(0, 0, 2), V(0, 5, 4)},
	}
	for i, tc := range testPoints {
		want := wantBlocked(tc.p, tc.l)
		got := rd.InShadow(scene, tc.p, V(0, 1, 0), tc.l)
		if got != want {
			t.Fatalf("oblique shadow case %d: InShadow(%v -> %v)=%v want %v", i, tc.p, tc.l, got, want)
		}
	}
}

func TestHidden_mesh_watertight_topology(t *testing.T) {
	mat := DiffuseMat(V(0.8, 0.8, 0.8))

	// Genus 0: sphere minus an overlapping sphere (a dent open to the outside).
	R, r, d := 0.8, 0.45, 0.55
	dent := Difference(
		Leaf(NewSphere(R, Identity(), mat)),
		Leaf(NewSphere(r, Translate(0, 0, d), mat)),
	)
	bounds := AABB{Min: V(-1.1, -1.1, -1.1), Max: V(1.1, 1.1, 1.1)}
	mesh := SDFMesh(dent, bounds, 27)
	if len(mesh.Triangles) < 100 || len(mesh.Vertices) < 50 {
		t.Fatalf("sphere-dent mesh too small: V=%d F=%d", len(mesh.Vertices), len(mesh.Triangles))
	}
	if !mesh.IsWatertight() {
		t.Fatalf("sphere-dent mesh is not watertight/consistently oriented")
	}
	if chi := mesh.EulerCharacteristic(); chi != 2 {
		t.Fatalf("sphere-dent Euler characteristic = %d, want 2", chi)
	}
	// Analytic volume: V(A) - V(A ∩ B) (spherical lens formula).
	lens := math.Pi * math.Pow(R+r-d, 2) * (d*d + 2*d*(R+r) - 3*math.Pow(R-r, 2)) / (12 * d)
	wantVol := 4.0/3.0*math.Pi*R*R*R - lens
	vol := mesh.SignedVolume()
	if vol <= 0 || math.Abs(vol-wantVol)/wantVol > 0.03 {
		t.Fatalf("sphere-dent signed volume = %.6f, want %.6f within 3%%", vol, wantVol)
	}

	// Genus 1: box with a cylindrical through-hole along Y.
	box := NewBox(V(0.9, 0.55, 0.9), Identity(), mat)
	hole := NewCylinder(0.38, 1.2, Identity(), mat)
	torus := Difference(Leaf(box), Leaf(hole))
	tbounds := AABB{Min: V(-1.07, -1.07, -1.07), Max: V(1.06, 1.06, 1.06)}
	tm := SDFMesh(torus, tbounds, 27)
	if len(tm.Triangles) < 100 {
		t.Fatalf("box-hole mesh too small: V=%d F=%d", len(tm.Vertices), len(tm.Triangles))
	}
	if !tm.IsWatertight() {
		t.Fatalf("box-hole mesh is not watertight/consistently oriented")
	}
	if chi := tm.EulerCharacteristic(); chi != 0 {
		t.Fatalf("box-hole Euler characteristic = %d, want 0 (genus 1)", chi)
	}
	wantTorusVol := 8*0.9*0.55*0.9 - math.Pi*0.38*0.38*1.1
	tvol := tm.SignedVolume()
	if tvol <= 0 || math.Abs(tvol-wantTorusVol)/wantTorusVol > 0.03 {
		t.Fatalf("box-hole signed volume = %.6f, want %.6f within 3%%", tvol, wantTorusVol)
	}

	// OBJ export.
	obj := string(tm.EncodeOBJ())
	nv, nf := 0, 0
	for _, line := range strings.Split(obj, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(line, "v "):
			nv++
		case strings.HasPrefix(line, "f "):
			nf++
			fields := strings.Fields(line)
			if len(fields) != 4 {
				t.Fatalf("OBJ face should have 3 indices: %q", line)
			}
			for _, f := range fields[1:] {
				idx, err := strconv.Atoi(f)
				if err != nil || idx < 1 || idx > len(tm.Vertices) {
					t.Fatalf("OBJ face index invalid: %q", line)
				}
			}
		}
	}
	if nv != len(tm.Vertices) || nf != len(tm.Triangles) {
		t.Fatalf("OBJ export counts: v=%d (want %d) f=%d (want %d)", nv, len(tm.Vertices), nf, len(tm.Triangles))
	}

	// Binary STL export.
	stl := tm.EncodeSTL()
	wantLen := 84 + 50*len(tm.Triangles)
	if len(stl) != wantLen {
		t.Fatalf("STL length = %d, want %d", len(stl), wantLen)
	}
	if count := binary.LittleEndian.Uint32(stl[80:84]); int(count) != len(tm.Triangles) {
		t.Fatalf("STL triangle count = %d, want %d", count, len(tm.Triangles))
	}
}

// Reference PPM (64x48 binary P6, gzip+base64) produced by the reference oracle.
const t1ReferencePPMGzipB64 = "H4sIAAAAAAAA/+zUeXMTZ57AcTbFPQm73MlAgGBIOEzCAPHOTobBluQjqcrAkmSndieBMZn4ki1b1n3f93237qvvbrVuycxLWDL7mraebkmWjQ3erdra/OGqT1FCRbe+z/P8Hp6MHR97cOXBb4/f+/zz4zP/+mLfvn379u3bt2/fHk0/mZ16Mjv1eHbq8V/6wDd//G72/73t7eX97NPnL50+d+n0uQ9Pn7905vzl3kKe/HKXwO45iDx17sOTZy+ePHNh09mLp85ePH3uEncW07+8VXDxp89fGpT/01bcl6fOXuTW+PgXM0uz85JpLv5cL77f/Oshm6voL2H2xwXpiwUJMC95Mb8+O78+O7c+OyeenRP/H6XOr6gWROoFkXpxVbO0pl1a0wrFOqFYN/V49sz5y7vHb1kFu4QPubuwLNYKxVrhmka4pllaVS+tqhdFKpZyYUW5sKKYX1bML8vnhPI5oeynJSmwKNlj7fK6fkViEEkMIqlxVWZak5vFCsu60rqutElUNqnaLlU7ZBoHNzlg5t9Uvn0Jp8+DuyBT26Qqq1RllSgtEqV5XWFeV5jEcqNYblyTGdZkhlWpflWiE0l0onXtyrp2RaxZFquX19TCNZVwVbUkUi6JFIsrioUV+cKyfH5ZNi+UcvFSlU2mtsu1ToXOpdS7VQaPyuBVG30ak09r9ussAb01qLeGDLYQ9x/OybMX37jzW5YwOIIfXqxoTV6tyaMxejRGt9rgUuudKr1TpXModXaF1q7Q2OQaq1xtlaktMpVZqjRLlSaJwihRGNflBrFML5bp16S6NaluVaIVrWtE65oVsXpFrNKafVykwRYy2sMmR8TsjFpcMas7bvMkbF7I7oUcvqTDn+pN/l7j+0fA3oJ/fzZvcYYtzrDZETLbgyZ70GQLGG1+o9VnsPj0Fq/e7NGZPDqTW2t0aY0ujcGp0TvUeodKZ1fpbEqtTamxKjQWudoiV5tlKpNMaZIqjRKFweKKcqlcp9OfcgXS7mDGE8p6wzlvOOeL5P3RgsUV+58Mz9ARnL1w5vzlxRWZyw+5fAmnL+70xh3emMMTtbujdnfE5grbXGGrM2R1BC2OoNkeMNv9JpvfZPMZrV6jxWuweAxmt97s1plcOqNTa3RqDQ6N3q7W29U6m8ufcgfSnmDGG8r6wjl/JB+IFgKxYjBeDCVKoUQ5DJUjEOwJZRZEiv9N/5kLH418bLR6/JGMP5z2hdO+UMoXSnmDSW8Q8gQgjz/h9sfdvrjLF3N5o05v1OmJODwRhztsd4XsrpDNGbQ6A1ZHwOLwW+x+s81ntnlNVq/R6jFa3L4I15wPxgqheDGcKIHgJBxNwtEUEkshsTQaT6NhqGT3xK5/cvvCh1dOnflgL/GffPD+/UsXbl677g/FA5FUJJEPx/PheC4Uy4Vi2VA0G4xmgpFMIJIOhFP+cMofSvpDSV8Q8gUhbyDhDcQ9/rjHH3P7Ym5f1OWNuLwRpyfs9IQd7pDDFbS7gjZnIBQvhBIgOwKVo8lyNAXHUkg8jcTTaCKDJjIYlO2JJotjv/39b+6NfXb3wad37392995nd+//5t6D+w/Gxv75X373xcObN0dvj94ZH+eNj/Pu3Pns8DvvvH/ivbujdzJ5OJEuxlMlIFmMJYsxqBCDClEoH03ko4ncfyate+QLJnyBuDcQ8/pjHn/U7YtGoFI0WY6lyrEUHE8jiTSSyKBQBoWyWDKLJXNYKoencrhY7UnlsUwB++Lh+O9+/+iLh+MP/zDxaJw/wZvkC6Ynp748euzdAcHk9L179w+/884HJ9678v6vSwiZziHJLJLMwskMnMyUoUwZSpehdAlKlxKp4quUbe9C0VQokgxGksEwFAhD8VQ5nobZbATKoMksmsxiqRwrj6dZIoVTpHAaHeEiTE3wpx9NCB5NCCZ4kzz+lGByRjA5LRBMHT327oED/3DgwAHQL5ji8yePHTl68tTZ9y9ehTE6UwBrz+TRgXQO6YM1WsurlPXntB3IDElv9yptj0G5WCIbTWSj8UwknoFANsJmo1x2Oo+l83imAGQLhFBqGyihNIIzPMH0BH+Kx5/iC6YFkzMTPAGPL7h96+ahgwcPHz706A8PefxJHk8wwRNMTs0QVK2M0vkSwcKBIp4DsJ4CpjPYXqVtP3Myjr8P+XkH9mS6AKWARDKfAtloms3OgAnBswU8WySyRSJXJBbXzYvr5gVxzwuhFiWq019+zZ+c4Qmm+YJpMO0T/IOHjhw+fPTgwcNHjh4/evy9Y7868Y8nz7574hRZaeBUrQRTRYDcrkxwjCbH8Lb/PevciWNYJldOZ8vpbGlrNp4rEjmwUSRQJudWDQM/iQCjPYhTtZmv/jg59dWjcd4j9rYePHTk4KEjx351gv/l020EX30Ho/Q2ZYDqQSizxVU3rTb24L9yTk6+iOYKSK6AZAvcaXLnSxTKJKfIbRpC/bisY2l7hNpn8/JVmZmsNPiCyQke//bonYOHjvC//AYEz7wGLOFbFGeGVIZFfCGrzV03inayuptSGS+yhrPZY6VKMFVCqBLC7RJdRiuzS2pgUT27qPoL6/u/SiVKy9ePv4ERHEEJwW7x/SV4vAGcrG7zp+eif3smmv/Tc7vDWzOsDBFtMu4MRikYJWGELLLZ/WaKawanjFVgrIJgFQRnEJx5Pq98Pq94Pq94xpmTP5uTfzHx9aWrt54+ffqmeLb/xvlTJF3vq3G++2Hlux+Wv/1h2enyV/XLVf3KFoY3wcDZ0ShOg2Y2G+5ns80gG5w1wWBEFSABnKx9/5OMJf3k9ucfXb9z6erNQCD0lv6ZpzfOnUJQAkEJlEVVGpxvvxd+82chX/CE0S1v0r8FQVUJEMPgJMM200g/u9/McM3sQddwskZQnDpB18swWi6j4E8WlIi/tR9V/IjhFIZTOIfo+ebPS0//Y5HHf1zRCnt0WzA7oeg61T9EpHePNrP787nZPDh6btNgBIMRDAGTD5RLhXDI/+LFX3eLh2LBsmqBIGlWhSArJIeq3BgduzE6duvaTVqzBGi3qADCHTCNCtOggTrGZffvVL+5NtRcHxw3zTRQjOBgGInh5NXro3Apj8KFcjGbz0ApKJKIhaB4OJuOw8UMjuRJrEhiRRorUhRD0dtUabp67eNPb43cpNSLlGZgieKWs4ve4xRDUszu2ZvNNNOkmWal2mRngBwMwNXroxwMzuFIvkKiFF6qEGWGQqo0ymEohCbKFA7TlSpdqVYqtR5m08jHn5LqBdYih9od9zgNgBcOZw+2mu5nV9jsSrXJVFtMrUUQNMBOAklWBv0EWiLQAoUVaaJcIWHQz2IoBPyVgCtMjWHqQHVX1Z284d8DDJvdL6eZbdktLpuptaq1drXW5oaWpCrcMFz9+A7Xf3nkFomVKaxI4SWwBHYVHJqAL4/cBnm1xja1WpPVqNUazXpzj2q15vBL3rDbvew6UKu3B3NL00x/GKqD/ssjtz4auUHhZRov00RPhUSvjNxmUxu1enOgDrT6wOdWY6+GH6zVmzS4y69ntwbZtXqn1gAGzYPpZZgad47cEkY++fTKtdvDPro2Wm+0esGN1kADaPeBz+3mXjU4/Wd3z25z2XVOs7vZzAyNa28SNreXKx8Et1qdBhc8+GlWE+iwwOd2q9NudTp70OT0nu30smu7Zjf6hm5ZY1t2vd5sNtvgTPvNrTbQbnfb7W6r1enVtrZoDem0uzvqvqbFaXE62za8nz1U3uo2WxvN1sZm81D2YJ97Pf3mng6r3e3X9n99q3a72+10u52NvWi3Ob2f2HXDW90Gmw20ge23b3OSwWy0Wp3h5k5nY6Dd2exkbbQ723U7GxvdPRl6LfCGDefKW+2XnB0u4GCS2e1l4/vv7/aBHQN7O1w7tLqXne7LTuflRndnL1/T2are7DReL28PlXeAduflcHP/Ara3TPKgH5Rz798WvP3Xu6yXGwN/e6vusO7f/jsAAP//7iwqww0kAAA="

func parsePPM(t *testing.T, data []byte) (int, int, []byte) {
	t.Helper()
	if len(data) < 10 || string(data[:2]) != "P6" {
		t.Fatalf("not a binary PPM (P6): %q", string(data[:min(24, len(data))]))
	}
	pos := 2
	readToken := func() string {
		for pos < len(data) {
			c := data[pos]
			if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
				pos++
				continue
			}
			if c == '#' {
				for pos < len(data) && data[pos] != '\n' {
					pos++
				}
				continue
			}
			break
		}
		start := pos
		for pos < len(data) && data[pos] != ' ' && data[pos] != '\t' && data[pos] != '\r' && data[pos] != '\n' {
			pos++
		}
		return string(data[start:pos])
	}
	wTok := readToken()
	hTok := readToken()
	mTok := readToken()
	w, err1 := strconv.Atoi(wTok)
	h, err2 := strconv.Atoi(hTok)
	maxv, err3 := strconv.Atoi(mTok)
	if err1 != nil || err2 != nil || err3 != nil || w <= 0 || h <= 0 {
		t.Fatalf("bad PPM header tokens %q %q %q", wTok, hTok, mTok)
	}
	if maxv != 255 {
		t.Fatalf("PPM maxval = %d, want 255", maxv)
	}
	if pos < len(data) && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
		pos++
	}
	pix := data[pos:]
	if len(pix) != w*h*3 {
		t.Fatalf("PPM pixel payload = %d bytes, want %d (%dx%dx3)", len(pix), w*h*3, w, h)
	}
	return w, h, pix
}

func TestHidden_render_psnr(t *testing.T) {
	if t1ReferencePPMGzipB64 == "" {
		t.Fatalf("reference image missing in hidden test")
	}
	raw, err := base64.StdEncoding.DecodeString(t1ReferencePPMGzipB64)
	if err != nil {
		t.Fatalf("decode reference: %v", err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("gunzip reference: %v", err)
	}
	refData, err := io.ReadAll(zr)
	if err != nil {
		t.Fatalf("read reference: %v", err)
	}
	_ = zr.Close()
	rw, rh, rpix := parsePPM(t, refData)
	if rw != 64 || rh != 48 {
		t.Fatalf("reference dimensions %dx%d, want 64x48", rw, rh)
	}

	img := RenderCanonical(64, 48, 3)
	if img.Width != 64 || img.Height != 48 || len(img.Pix) != 64*48 {
		t.Fatalf("RenderCanonical returned wrong image dimensions")
	}
	candData := img.EncodePPM()
	cw, ch, cpix := parsePPM(t, candData)
	if cw != rw || ch != rh {
		t.Fatalf("candidate dimensions %dx%d, want %dx%d", cw, ch, rw, rh)
	}

	var mse, sum, sumSq float64
	for i := range rpix {
		d := float64(cpix[i]) - float64(rpix[i])
		mse += d * d
		v := float64(cpix[i])
		sum += v
		sumSq += v * v
	}
	n := float64(len(rpix))
	mse /= n
	mean := sum / n
	std := math.Sqrt(math.Max(0, sumSq/n-mean*mean))
	if std < 12 {
		t.Fatalf("candidate render is nearly blank (std=%.2f, mean=%.2f)", std, mean)
	}
	psnr := 10 * math.Log10((255.0*255.0)/mse)
	if psnr < 32.0 {
		t.Fatalf("PSNR = %.2f dB (RMSE %.2f) < 32 dB", psnr, math.Sqrt(mse))
	}
}
'''

_T1_CHECKS: list[tuple[str, float]] = [
    ("csg_hollow_shell", 2.0),
    ("csg_boolean_transforms", 2.0),
    ("ray_aabb_slab", 2.0),
    ("bvh_equivalence", 2.0),
    ("bvh_visits", 2.0),
    ("optics_snell_tir", 2.0),
    ("energy_bounds", 2.0),
    ("shadow_bias", 2.0),
    ("mesh_watertight_topology", 2.0),
    ("render_psnr", 2.0),
]


def _grade_t1(workdir: Path) -> list[CheckResult]:
    return grade_with_hidden_go(workdir, _T1_HIDDEN, _T1_CHECKS, timeout=90.0, race=True)


# ---------------------------------------------------------------------------
# Task 2: pbr_shader_rasterizer (15 pts)
# ---------------------------------------------------------------------------


_T2_STARTER: dict[str, str] = {
    "go.mod": r'''module raster3d

go 1.21
''',
    "math3d.go": r'''package raster3d

import "math"

// Vec2 is a 2D vector.
type Vec2 struct{ X, Y float64 }

// Vec3 is a 3D vector.
type Vec3 struct{ X, Y, Z float64 }

// Vec4 is a homogeneous 4D vector.
type Vec4 struct{ X, Y, Z, W float64 }

func V2(x, y float64) Vec2       { return Vec2{x, y} }
func V3(x, y, z float64) Vec3    { return Vec3{x, y, z} }
func V4(x, y, z, w float64) Vec4 { return Vec4{x, y, z, w} }

func (a Vec2) Add(b Vec2) Vec2    { return Vec2{a.X + b.X, a.Y + b.Y} }
func (a Vec2) Sub(b Vec2) Vec2    { return Vec2{a.X - b.X, a.Y - b.Y} }
func (a Vec2) Mul(s float64) Vec2 { return Vec2{a.X * s, a.Y * s} }

func (a Vec3) Add(b Vec3) Vec3    { return Vec3{a.X + b.X, a.Y + b.Y, a.Z + b.Z} }
func (a Vec3) Sub(b Vec3) Vec3    { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func (a Vec3) Mul(s float64) Vec3 { return Vec3{a.X * s, a.Y * s, a.Z * s} }
func (a Vec3) Div(s float64) Vec3 { return Vec3{a.X / s, a.Y / s, a.Z / s} }
func (a Vec3) MulV(b Vec3) Vec3   { return Vec3{a.X * b.X, a.Y * b.Y, a.Z * b.Z} }
func (a Vec3) Neg() Vec3          { return Vec3{-a.X, -a.Y, -a.Z} }
func (a Vec3) Dot(b Vec3) float64 { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }

func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{
		a.Y*b.Z - a.Z*b.Y,
		a.Z*b.X - a.X*b.Z,
		a.X*b.Y - a.Y*b.X,
	}
}

func (a Vec3) LengthSq() float64 { return a.Dot(a) }
func (a Vec3) Length() float64   { return math.Sqrt(a.LengthSq()) }

func (a Vec3) Normalize() Vec3 {
	l := a.Length()
	if l == 0 {
		return Vec3{}
	}
	return a.Div(l)
}

func (a Vec3) Abs() Vec3 {
	return Vec3{math.Abs(a.X), math.Abs(a.Y), math.Abs(a.Z)}
}

func (a Vec4) Add(b Vec4) Vec4    { return Vec4{a.X + b.X, a.Y + b.Y, a.Z + b.Z, a.W + b.W} }
func (a Vec4) Sub(b Vec4) Vec4    { return Vec4{a.X - b.X, a.Y - b.Y, a.Z - b.Z, a.W - b.W} }
func (a Vec4) Mul(s float64) Vec4 { return Vec4{a.X * s, a.Y * s, a.Z * s, a.W * s} }
func (a Vec4) XYZ() Vec3          { return Vec3{a.X, a.Y, a.Z} }

// Mat3 is a 3x3 matrix stored row-major.
type Mat3 [3][3]float64

func (m Mat3) MulVec(v Vec3) Vec3 {
	return Vec3{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z,
	}
}

// Mat4 is a 4x4 matrix stored row-major and applied to column vectors: v' = M * v.
type Mat4 [4][4]float64

func Identity() Mat4 {
	var m Mat4
	m[0][0], m[1][1], m[2][2], m[3][3] = 1, 1, 1, 1
	return m
}

func Translation(x, y, z float64) Mat4 {
	m := Identity()
	m[0][3], m[1][3], m[2][3] = x, y, z
	return m
}

func Scaling(x, y, z float64) Mat4 {
	m := Identity()
	m[0][0], m[1][1], m[2][2] = x, y, z
	return m
}

func RotationX(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[1][1], m[1][2] = c, -s
	m[2][1], m[2][2] = s, c
	return m
}

func RotationY(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][2] = c, s
	m[2][0], m[2][2] = -s, c
	return m
}

func RotationZ(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][1] = c, -s
	m[1][0], m[1][1] = s, c
	return m
}

// Mul returns m * n (n is applied first, then m).
func (m Mat4) Mul(n Mat4) Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			var s float64
			for k := 0; k < 4; k++ {
				s += m[r][k] * n[k][c]
			}
			out[r][c] = s
		}
	}
	return out
}

func (m Mat4) MulVec4(v Vec4) Vec4 {
	return Vec4{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z + m[0][3]*v.W,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z + m[1][3]*v.W,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z + m[2][3]*v.W,
		m[3][0]*v.X + m[3][1]*v.Y + m[3][2]*v.Z + m[3][3]*v.W,
	}
}

func (m Mat4) TransformPoint(p Vec3) Vec3 {
	v := m.MulVec4(Vec4{p.X, p.Y, p.Z, 1})
	if v.W != 0 && v.W != 1 {
		return Vec3{v.X / v.W, v.Y / v.W, v.Z / v.W}
	}
	return Vec3{v.X, v.Y, v.Z}
}

func (m Mat4) TransformDir(d Vec3) Vec3 {
	v := m.MulVec4(Vec4{d.X, d.Y, d.Z, 0})
	return Vec3{v.X, v.Y, v.Z}
}

func (m Mat4) Transpose() Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = m[c][r]
		}
	}
	return out
}

// Inverse returns the general 4x4 matrix inverse via Gauss-Jordan elimination.
func (m Mat4) Inverse() Mat4 {
	var a [4][8]float64
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			a[r][c] = m[r][c]
		}
		a[r][4+r] = 1
	}
	for col := 0; col < 4; col++ {
		pivot := col
		for r := col + 1; r < 4; r++ {
			if math.Abs(a[r][col]) > math.Abs(a[pivot][col]) {
				pivot = r
			}
		}
		if math.Abs(a[pivot][col]) < 1e-15 {
			return Identity()
		}
		a[col], a[pivot] = a[pivot], a[col]
		div := a[col][col]
		for c := 0; c < 8; c++ {
			a[col][c] /= div
		}
		for r := 0; r < 4; r++ {
			if r == col {
				continue
			}
			f := a[r][col]
			if f == 0 {
				continue
			}
			for c := 0; c < 8; c++ {
				a[r][c] -= f * a[col][c]
			}
		}
	}
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = a[r][4+c]
		}
	}
	return out
}

// NormalMatrix returns the inverse-transpose of the upper-left 3x3 block.
func (m Mat4) NormalMatrix() Mat3 {
	inv := m.Inverse()
	var n Mat3
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			n[r][c] = inv[c][r]
		}
	}
	return n
}

// LookAt returns a view matrix looking from eye toward target.
func LookAt(eye, target, up Vec3) Mat4 {
	f := target.Sub(eye).Normalize()
	s := f.Cross(up).Normalize()
	u := s.Cross(f)
	var m Mat4
	m[0][0], m[0][1], m[0][2], m[0][3] = s.X, s.Y, s.Z, -s.Dot(eye)
	m[1][0], m[1][1], m[1][2], m[1][3] = u.X, u.Y, u.Z, -u.Dot(eye)
	m[2][0], m[2][1], m[2][2], m[2][3] = f.X, f.Y, f.Z, -f.Dot(eye)
	m[3][3] = 1
	return m
}

// Perspective returns a right-handed OpenGL-style perspective projection.
// fovYDeg is the vertical field of view in degrees. View-space points in front of
// the camera have negative z; the near plane z=-near maps to NDC z=-1 and the far
// plane z=-far maps to NDC z=+1. Clip coordinates satisfy -w <= x,y,z <= w.
func Perspective(fovYDeg, aspect, near, far float64) Mat4 {
	t := 1.0 / math.Tan(fovYDeg*math.Pi/360.0)
	var m Mat4
	m[0][0] = t / aspect
	m[1][1] = t
	m[2][2] = -(far + near) / (far - near)
	m[2][3] = -2 * far * near / (far - near)
	m[3][2] = -1
	return m
}

// Ortho returns a right-handed orthographic projection mapping view-space
// [left,right] x [bottom,top] x [-far,-near] to NDC [-1,1]^3.
func Ortho(left, right, bottom, top, near, far float64) Mat4 {
	var m Mat4
	m[0][0] = 2 / (right - left)
	m[1][1] = 2 / (top - bottom)
	m[2][2] = -2 / (far - near)
	m[0][3] = -(right + left) / (right - left)
	m[1][3] = -(top + bottom) / (top - bottom)
	m[2][3] = -(far + near) / (far - near)
	m[3][3] = 1
	return m
}
''',
    "camera.go": r'''package raster3d

// Camera is a perspective pinhole camera with a right-handed view convention.
type Camera struct {
	Position Vec3
	Target   Vec3
	Up       Vec3
	FOVY     float64 // vertical field of view in degrees
	Aspect   float64
	Near     float64
	Far      float64
}

func NewCamera(pos, target, up Vec3, fovYDeg, aspect, near, far float64) Camera {
	return Camera{
		Position: pos,
		Target:   target,
		Up:       up,
		FOVY:     fovYDeg,
		Aspect:   aspect,
		Near:     near,
		Far:      far,
	}
}

func (c Camera) ViewMatrix() Mat4       { return LookAt(c.Position, c.Target, c.Up) }
func (c Camera) ProjectionMatrix() Mat4 { return Perspective(c.FOVY, c.Aspect, c.Near, c.Far) }

// ViewProjection combines the view and projection matrices.
func (c Camera) ViewProjection() Mat4 {
	return c.ViewMatrix().Mul(c.ProjectionMatrix())
}

// ClipPoint transforms a world-space point to homogeneous clip space.
func (c Camera) ClipPoint(p Vec3) Vec4 {
	return c.ViewProjection().MulVec4(Vec4{p.X, p.Y, p.Z, 1})
}
''',
    "clip.go": r'''package raster3d

// ClipPolygonNear clips a homogeneous clip-space polygon against the near plane.
func ClipPolygonNear(poly []Vec4) []Vec4 {
	out := make([]Vec4, 0, len(poly))
	for _, v := range poly {
		if v.Z+v.W >= 0 {
			out = append(out, v)
		}
	}
	return out
}

// ClipPolygonFrustum clips a homogeneous clip-space polygon against the frustum.
func ClipPolygonFrustum(poly []Vec4) []Vec4 {
	out := make([]Vec4, 0, len(poly))
	for _, v := range poly {
		if v.Z+v.W >= 0 && v.W-v.Z >= 0 && v.X+v.W >= 0 && v.W-v.X >= 0 && v.Y+v.W >= 0 && v.W-v.Y >= 0 {
			out = append(out, v)
		}
	}
	return out
}
''',
    "raster.go": r'''package raster3d

import (
	"bytes"
	"fmt"
	"math"
)

// Vertex is a model-space mesh vertex.
type Vertex struct {
	Pos    Vec3
	Normal Vec3
	UV     Vec2
}

// Framebuffer holds linear RGB color plus debug buffers for the winning fragment
// at each pixel. Depth is cleared to 1.0 (far); 0.0 is the near plane.
type Framebuffer struct {
	Width, Height int
	Color         []Vec3    // linear RGB
	Depth         []float64 // [0,1], smaller is closer
	UV            []Vec2    // perspective-correct interpolated UV
	Normal        []Vec3    // normalized world-space shading normal
	Coverage      []int     // number of fragments written to each pixel
}

func NewFramebuffer(width, height int) *Framebuffer {
	n := width * height
	fb := &Framebuffer{
		Width:    width,
		Height:   height,
		Color:    make([]Vec3, n),
		Depth:    make([]float64, n),
		UV:       make([]Vec2, n),
		Normal:   make([]Vec3, n),
		Coverage: make([]int, n),
	}
	for i := range fb.Depth {
		fb.Depth[i] = 1.0
	}
	return fb
}

func (fb *Framebuffer) Clear(color Vec3) {
	for i := range fb.Color {
		fb.Color[i] = color
		fb.Depth[i] = 1.0
		fb.UV[i] = Vec2{}
		fb.Normal[i] = Vec3{}
		fb.Coverage[i] = 0
	}
}

func (fb *Framebuffer) At(x, y int) Vec3 { return fb.Color[y*fb.Width+x] }

// EncodePPM encodes the framebuffer as binary P6 PPM, applying exposure, ACES
// tone mapping and the sRGB transfer curve.
func (fb *Framebuffer) EncodePPM(exposure float64) []byte {
	if exposure <= 0 {
		exposure = 1.0
	}
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "P6\n%d %d\n255\n", fb.Width, fb.Height)
	out := make([]byte, 0, len(fb.Color)*3)
	toByte := func(x float64) byte {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 255
		}
		return byte(x*255.0 + 0.5)
	}
	for _, c := range fb.Color {
		s := LinearToSRGB(ToneMapACES(c.Mul(exposure)))
		out = append(out, toByte(s.X), toByte(s.Y), toByte(s.Z))
	}
	buf.Write(out)
	return buf.Bytes()
}

// Renderer draws indexed triangle meshes into a framebuffer.
// If Shadow is non-nil, its visibility multiplies Lights[0] (the primary light);
// remaining lights are unshadowed.
type Renderer struct {
	Camera       Camera
	FB           *Framebuffer
	Lights       []DirectionalLight
	Ambient      Vec3
	Shadow       *ShadowMap
	CullBackface bool
	Exposure     float64
}

func NewRenderer(cam Camera, fb *Framebuffer) *Renderer {
	return &Renderer{Camera: cam, FB: fb, Exposure: 1.0}
}

type clipVertex struct {
	clip  Vec4
	world Vec3
	norm  Vec3
	uv    Vec2

	sx, sy, depth, invW float64
}

func clampInt(x, lo, hi int) int {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// edge2D returns the signed edge function (b-a) x (p-a) in screen space.
func edge2D(ax, ay, bx, by, px, py float64) float64 {
	return (bx-ax)*(py-ay) - (by-ay)*(px-ax)
}

// isTopLeft reports whether edge a->b is a top or left edge under the fill rule.
func isTopLeft(ax, ay, bx, by float64) bool {
	return (ay == by && bx < ax) || by > ay
}

// insideEdge applies the inside test with the top-left tie-breaking rule.
// area2 is the signed screen-space area of the triangle (negative = front-facing).
func insideEdge(e, area2, ax, ay, bx, by float64) bool {
	if area2 < 0 {
		return e < 0 || (e == 0 && isTopLeft(ax, ay, bx, by))
	}
	return e > 0 || (e == 0 && isTopLeft(ax, ay, bx, by))
}

func clipFrustumVerts(poly []clipVertex) []clipVertex {
	out := make([]clipVertex, 0, len(poly))
	for _, v := range poly {
		c := v.clip
		if c.Z+c.W >= 0 && c.W-c.Z >= 0 && c.X+c.W >= 0 && c.W-c.X >= 0 && c.Y+c.W >= 0 && c.W-c.Y >= 0 {
			out = append(out, v)
		}
	}
	return out
}

// Draw rasterizes the indexed triangles of verts transformed by model, shaded
// with mat. World-space positions and inverse-transpose-transformed normals are
// clipped in homogeneous clip space, perspective-divided, fill-ruled, depth
// tested, and perspective-correctly interpolated before shading.
func (r *Renderer) Draw(verts []Vertex, indices []int, model Mat4, mat Material) {
	if r == nil || r.FB == nil || r.Camera.Far <= r.Camera.Near || len(verts) == 0 {
		return
	}
	fb := r.FB
	if indices == nil {
		indices = make([]int, len(verts))
		for i := range indices {
			indices[i] = i
		}
	}
	vp := r.Camera.ViewProjection()
	nrmMat := model.NormalMatrix()
	for t := 0; t+2 < len(indices); t += 3 {
		var poly [3]clipVertex
		valid := true
		for k := 0; k < 3; k++ {
			vi := indices[t+k]
			if vi < 0 || vi >= len(verts) {
				valid = false
				break
			}
			v := verts[vi]
			wp := model.TransformPoint(v.Pos)
			wn := nrmMat.MulVec(v.Normal)
			poly[k] = clipVertex{
				clip:  vp.MulVec4(V4(wp.X, wp.Y, wp.Z, 1)),
				world: wp,
				norm:  wn,
				uv:    v.UV,
			}
		}
		if !valid {
			continue
		}
		clipped := clipFrustumVerts(poly[:])
		if len(clipped) < 3 {
			continue
		}
		for i := range clipped {
			w := clipped[i].clip.W
			if w <= 1e-12 {
				w = 1e-12
			}
			invW := 1.0 / w
			ndcX := clipped[i].clip.X * invW
			ndcY := clipped[i].clip.Y * invW
			ndcZ := clipped[i].clip.Z * invW
			clipped[i].sx = (ndcX*0.5 + 0.5) * float64(fb.Width)
			clipped[i].sy = (1.0 - (ndcY*0.5 + 0.5)) * float64(fb.Height)
			clipped[i].depth = ndcZ*0.5 + 0.5
			clipped[i].invW = invW
		}
		for i := 1; i+1 < len(clipped); i++ {
			r.rasterTriangle(clipped[0], clipped[i], clipped[i+1], mat)
		}
	}
}

func (r *Renderer) rasterTriangle(a, b, c clipVertex, mat Material) {
	fb := r.FB
	area2 := edge2D(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy)
	if area2 == 0 || math.IsNaN(area2) {
		return
	}
	if r.CullBackface && area2 < 0 {
		return
	}
	minX := int(math.Floor(math.Min(a.sx, math.Min(b.sx, c.sx))))
	maxX := int(math.Ceil(math.Max(a.sx, math.Max(b.sx, c.sx))))
	minY := int(math.Floor(math.Min(a.sy, math.Min(b.sy, c.sy))))
	maxY := int(math.Ceil(math.Max(a.sy, math.Max(b.sy, c.sy))))
	if minX < 0 {
		minX = 0
	}
	if minY < 0 {
		minY = 0
	}
	if maxX > fb.Width-1 {
		maxX = fb.Width - 1
	}
	if maxY > fb.Height-1 {
		maxY = fb.Height - 1
	}
	for y := minY; y <= maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x <= maxX; x++ {
			px := float64(x) + 0.5
			e0 := edge2D(b.sx, b.sy, c.sx, c.sy, px, py)
			e1 := edge2D(c.sx, c.sy, a.sx, a.sy, px, py)
			e2 := edge2D(a.sx, a.sy, b.sx, b.sy, px, py)
			if area2 < 0 {
				if e0 > 0 || e1 > 0 || e2 > 0 {
					continue
				}
			} else if e0 < 0 || e1 < 0 || e2 < 0 {
				continue
			}
			wA, wB, wC := e0/area2, e1/area2, e2/area2
			depth := wA*a.depth + wB*b.depth + wC*c.depth
			if depth < 0 || depth >= 1.0 || math.IsNaN(depth) {
				continue
			}
			idx := y*fb.Width + x
			if depth > fb.Depth[idx] {
				continue
			}
			pA, pB, pC := wA, wB, wC
			wp := a.world.Mul(pA).Add(b.world.Mul(pB)).Add(c.world.Mul(pC))
			nn := a.norm.Mul(pA).Add(b.norm.Mul(pB)).Add(c.norm.Mul(pC))
			uv := a.uv.Mul(pA).Add(b.uv.Mul(pB)).Add(c.uv.Mul(pC))

			fb.Depth[idx] = depth
			fb.UV[idx] = uv
			if nn.LengthSq() > 0 {
				fb.Normal[idx] = nn.Normalize()
			} else {
				fb.Normal[idx] = Vec3{}
			}
			fb.Coverage[idx]++
			fb.Color[idx] = r.shadePixel(wp, nn, mat)
		}
	}
}

func (r *Renderer) shadePixel(p, n Vec3, mat Material) Vec3 {
	V := r.Camera.Position.Sub(p).Normalize()
	N := n.Normalize()
	if N.LengthSq() == 0 {
		N = V
	}
	if N.Dot(V) < 0 {
		N = N.Neg()
	}
	out := mat.Emissive
	for i, l := range r.Lights {
		L := l.Direction.Normalize()
		sh := 1.0
		if i == 0 && r.Shadow != nil {
			sh = r.Shadow.Sample(p, N)
		}
		out = out.Add(DirectLight(N, V, L, mat, l, sh))
	}
	if r.Ambient.LengthSq() > 0 {
		kD := 1.0 - clamp01(mat.Metallic)
		out = out.Add(mat.BaseColor.Mul(kD).MulV(r.Ambient))
	}
	return out
}

// -----------------------------------------------------------------------------
// Canonical PBR scene (fixed geometry, camera and lighting)
// -----------------------------------------------------------------------------

type sceneItem struct {
	verts   []Vertex
	indices []int
	model   Mat4
	mat     Material
}

func makeGroundQuad(half float64) ([]Vertex, []int) {
	h := half
	verts := []Vertex{
		{Pos: V3(-h, 0, -h), Normal: V3(0, 1, 0), UV: V2(0, 0)},
		{Pos: V3(-h, 0, h), Normal: V3(0, 1, 0), UV: V2(0, 1)},
		{Pos: V3(h, 0, h), Normal: V3(0, 1, 0), UV: V2(1, 1)},
		{Pos: V3(h, 0, -h), Normal: V3(0, 1, 0), UV: V2(1, 0)},
	}
	return verts, []int{0, 1, 2, 0, 2, 3}
}

func makeCube() ([]Vertex, []int) {
	type face struct {
		n              Vec3
		c0, c1, c2, c3 Vec3
	}
	h := 0.5
	faces := []face{
		{V3(1, 0, 0), V3(h, -h, -h), V3(h, h, -h), V3(h, h, h), V3(h, -h, h)},
		{V3(-1, 0, 0), V3(-h, -h, h), V3(-h, h, h), V3(-h, h, -h), V3(-h, -h, -h)},
		{V3(0, 1, 0), V3(-h, h, -h), V3(-h, h, h), V3(h, h, h), V3(h, h, -h)},
		{V3(0, -1, 0), V3(-h, -h, -h), V3(h, -h, -h), V3(h, -h, h), V3(-h, -h, h)},
		{V3(0, 0, 1), V3(-h, -h, h), V3(h, -h, h), V3(h, h, h), V3(-h, h, h)},
		{V3(0, 0, -1), V3(h, -h, -h), V3(-h, -h, -h), V3(-h, h, -h), V3(h, h, -h)},
	}
	uvs := [4]Vec2{V2(0, 0), V2(1, 0), V2(1, 1), V2(0, 1)}
	var verts []Vertex
	var indices []int
	for _, f := range faces {
		base := len(verts)
		cs := [4]Vec3{f.c0, f.c1, f.c2, f.c3}
		for i := 0; i < 4; i++ {
			verts = append(verts, Vertex{Pos: cs[i], Normal: f.n, UV: uvs[i]})
		}
		indices = append(indices, base, base+1, base+2, base, base+2, base+3)
	}
	return verts, indices
}

// makeSphere builds a unit UV sphere centered at the origin with smooth outward
// normals and outward (CCW) winding.
func makeSphere(slices, stacks int) ([]Vertex, []int) {
	if slices < 3 {
		slices = 3
	}
	if stacks < 2 {
		stacks = 2
	}
	var verts []Vertex
	var indices []int
	dir := func(theta, phi float64) Vec3 {
		st := math.Sin(theta)
		return V3(st*math.Cos(phi), math.Cos(theta), st*math.Sin(phi))
	}
	for i := 0; i <= stacks; i++ {
		theta := math.Pi * float64(i) / float64(stacks)
		for j := 0; j <= slices; j++ {
			phi := 2 * math.Pi * float64(j) / float64(slices)
			d := dir(theta, phi)
			verts = append(verts, Vertex{
				Pos:    d,
				Normal: d,
				UV:     V2(float64(j)/float64(slices), float64(i)/float64(stacks)),
			})
		}
	}
	row := slices + 1
	for i := 0; i < stacks; i++ {
		for j := 0; j < slices; j++ {
			a := i*row + j
			b := (i+1)*row + j
			c := (i+1)*row + j + 1
			d := i*row + j + 1
			if i != 0 {
				indices = append(indices, a, c, b)
			}
			if i != stacks-1 {
				indices = append(indices, a, d, c)
			}
		}
	}
	return verts, indices
}

func buildCanonicalPBR(width, height int) (*Renderer, []sceneItem) {
	aspect := float64(width) / float64(height)
	cam := NewCamera(V3(3.2, 2.4, 4.6), V3(0, 0.7, 0), V3(0, 1, 0), 38, aspect, 0.1, 50)
	fb := NewFramebuffer(width, height)
	fb.Clear(V3(0.05, 0.07, 0.10))

	groundVerts, groundIdx := makeGroundQuad(6.0)
	groundMat := Material{BaseColor: V3(0.55, 0.57, 0.60), Metallic: 0, Roughness: 0.85}

	cubeVerts, cubeIdx := makeCube()
	boxModel := Translation(1.25, 0.47, -0.35).Mul(RotationY(0.6)).Mul(RotationX(0.2)).Mul(Scaling(0.85, 0.84, 0.65))
	boxMat := Material{BaseColor: V3(0.85, 0.30, 0.18), Metallic: 0.0, Roughness: 0.38}

	sphereVerts, sphereIdx := makeSphere(24, 16)
	sphereModel := Translation(-0.95, 0.66, 0.35).Mul(Scaling(0.66, 0.66, 0.66))
	sphereMat := Material{BaseColor: V3(0.95, 0.78, 0.35), Metallic: 1.0, Roughness: 0.22}

	smallVerts, smallIdx := makeSphere(16, 12)
	smallModel := Translation(0.15, 0.34, 1.15).Mul(Scaling(0.34, 0.34, 0.34))
	smallMat := Material{BaseColor: V3(0.16, 0.42, 0.78), Metallic: 0.0, Roughness: 0.12}

	items := []sceneItem{
		{groundVerts, groundIdx, Identity(), groundMat},
		{cubeVerts, cubeIdx, boxModel, boxMat},
		{sphereVerts, sphereIdx, sphereModel, sphereMat},
		{smallVerts, smallIdx, smallModel, smallMat},
	}

	sun := DirectionalLight{Direction: V3(0.5, 0.9, 0.6).Normalize(), Color: V3(1.0, 0.96, 0.9), Intensity: 3.0}
	fill := DirectionalLight{Direction: V3(-0.6, 0.45, -0.5).Normalize(), Color: V3(0.6, 0.7, 0.9), Intensity: 0.9}
	ambient := V3(0.08, 0.09, 0.11)

	shadow := NewShadowMap(sun.Direction, V3(0, 0.5, 0), 5.0, 128, 0.001)
	for _, it := range items {
		shadow.RenderDepth(it.verts, it.indices, it.model)
	}

	r := NewRenderer(cam, fb)
	r.Lights = []DirectionalLight{sun, fill}
	r.Ambient = ambient
	r.Shadow = shadow
	r.CullBackface = true
	r.Exposure = 1.0
	return r, items
}

// RenderCanonicalPBR renders the fixed reference PBR scene (shadow-mapped
// ground, rotated dielectric box, metallic sphere, small dielectric sphere) as
// binary PPM bytes.
func RenderCanonicalPBR(width, height int) []byte {
	r, items := buildCanonicalPBR(width, height)
	for _, it := range items {
		r.Draw(it.verts, it.indices, it.model, it.mat)
	}
	return r.FB.EncodePPM(1.0)
}
''',
    "pbr.go": r'''package raster3d

import "math"

// Material describes a Cook-Torrance GGX metallic-roughness surface.
type Material struct {
	BaseColor Vec3
	Metallic  float64 // 0 = dielectric, 1 = metal
	Roughness float64 // 0..1 perceptual roughness
	Emissive  Vec3
}

// DirectionalLight is an infinitely distant light. Direction is the unit vector
// pointing TOWARD the light from any surface.
type DirectionalLight struct {
	Direction Vec3
	Color     Vec3
	Intensity float64
}

func clamp01(x float64) float64 {
	if x < 0 || math.IsNaN(x) {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// FresnelSchlick evaluates Schlick's Fresnel approximation component-wise.
func FresnelSchlick(cosTheta float64, F0 Vec3) Vec3 {
	c := clamp01(cosTheta)
	m := 1.0 - c
	p := m * m
	return Vec3{
		F0.X + (1.0-F0.X)*p,
		F0.Y + (1.0-F0.Y)*p,
		F0.Z + (1.0-F0.Z)*p,
	}
}

// DistributionGGX returns the Trowbridge-Reitz GGX normal distribution function.
func DistributionGGX(NdotH, roughness float64) float64 {
	if NdotH <= 0 {
		return 0
	}
	if roughness < 0.04 {
		roughness = 0.04
	}
	if roughness > 1 {
		roughness = 1
	}
	a := roughness * roughness
	a2 := a * a
	denom := NdotH*NdotH*(a2-1.0) + 1.0
	return a2 / (denom * denom)
}

// GeometrySchlickGGX returns one term of the Smith geometry function for
// direct lighting: k = (roughness + 1)^2 / 8, G1 = NdotX / (NdotX*(1-k) + k).
func GeometrySchlickGGX(NdotX, roughness float64) float64 {
	if NdotX <= 0 {
		return 0
	}
	if roughness < 0.04 {
		roughness = 0.04
	}
	if roughness > 1 {
		roughness = 1
	}
	k := (roughness + 1.0) * (roughness + 1.0) / 8.0
	return NdotX / (NdotX*(1.0-k) + k)
}

// GeometrySmith combines the two direct-light geometry terms.
func GeometrySmith(NdotV, NdotL, roughness float64) float64 {
	return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness)
}

// EvaluateBRDF returns the Cook-Torrance BRDF value (without the NdotL factor):
//
//	F0 = mix(0.04, BaseColor, Metallic)
//	H  = normalize(V + L)
//	F  = FresnelSchlick(max(dot(V,H),0), F0)
//	D  = DistributionGGX(max(dot(N,H),0), Roughness)
//	G  = GeometrySmith(dot(N,V), dot(N,L), Roughness)
//	diffuse  = (1 - F) * (1 - Metallic) * BaseColor / pi
//	specular = D * G * F / (4 * dot(N,V) * dot(N,L))
//
// The result is 0 when dot(N,V) <= 0 or dot(N,L) <= 0. Roughness is clamped to
// [0.04, 1] and Metallic to [0, 1].
func EvaluateBRDF(N, V, L Vec3, mat Material) Vec3 {
	N = N.Normalize()
	V = V.Normalize()
	L = L.Normalize()
	NdotV := N.Dot(V)
	NdotL := N.Dot(L)
	if NdotV <= 1e-9 || NdotL <= 1e-9 {
		return Vec3{}
	}
	metal := clamp01(mat.Metallic)
	F0 := Vec3{
		0.04*(1.0-metal) + mat.BaseColor.X*metal,
		0.04*(1.0-metal) + mat.BaseColor.Y*metal,
		0.04*(1.0-metal) + mat.BaseColor.Z*metal,
	}
	H := V.Add(L).Normalize()
	NdotH := math.Max(0, N.Dot(H))
	VdotH := math.Max(0, V.Dot(H))
	F := FresnelSchlick(VdotH, F0)
	D := DistributionGGX(NdotH, mat.Roughness)
	G := GeometrySmith(NdotV, NdotL, mat.Roughness)
	inv := 1.0 / (4.0 * NdotV * NdotL)
	spec := Vec3{
		D * G * F.X * inv,
		D * G * F.Y * inv,
		D * G * F.Z * inv,
	}
	kD := Vec3{
		1.0 - F.X,
		1.0 - F.Y,
		1.0 - F.Z,
	}
	diffuse := Vec3{
		kD.X * mat.BaseColor.X,
		kD.Y * mat.BaseColor.Y,
		kD.Z * mat.BaseColor.Z,
	}
	return diffuse.Add(spec)
}

// DirectLight returns the outgoing radiance contribution of one directional light:
// EvaluateBRDF(N,V,L,mat) * max(dot(N,L),0) * light.Color * light.Intensity * shadow.
func DirectLight(N, V, L Vec3, mat Material, light DirectionalLight, shadow float64) Vec3 {
	N = N.Normalize()
	L = L.Normalize()
	nDotL := N.Dot(L)
	if nDotL <= 0 {
		return Vec3{}
	}
	if shadow < 0 {
		shadow = 0
	}
	if shadow > 1 {
		shadow = 1
	}
	brdf := EvaluateBRDF(N, V, L, mat)
	scale := nDotL * light.Intensity * shadow
	return brdf.MulV(light.Color).Mul(scale)
}

// ToneMapACES tone maps linear radiance into [0,1].
func ToneMapACES(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		return x / (1.0 + x)
	}
	return Vec3{f(c.X), f(c.Y), f(c.Z)}
}

// LinearToSRGB applies gamma encoding to clamped linear [0,1] values.
func LinearToSRGB(c Vec3) Vec3 {
	f := func(x float64) float64 {
		return math.Pow(clamp01(x), 1.0/2.2)
	}
	return Vec3{f(c.X), f(c.Y), f(c.Z)}
}
''',
    "shadow.go": r'''package raster3d

import "math"

// ShadowMap stores an orthographic depth map rendered from a directional light.
type ShadowMap struct {
	Size       int
	Depth      []float64 // row-major (row 0 = top of light view), depth in [0,1], cleared to 1.0
	LightVP    Mat4      // world -> light clip-space view-projection
	LightDir   Vec3      // unit vector pointing toward the light
	Bias       float64   // depth bias subtracted from the sample depth (light-space [0,1] units)
	NormalBias float64   // world-space offset along the surface normal before projecting
}

// NewShadowMap builds an orthographic shadow map looking along -lightDir at
// center, covering a cube of half-extent radius. Bias is a depth bias in [0,1]
// light-space depth units; NormalBias is set to 1.5 texels in world units
// (1.5 * 2*radius / size).
func NewShadowMap(lightDir Vec3, center Vec3, radius float64, size int, bias float64) *ShadowMap {
	dir := lightDir.Normalize()
	if size < 1 {
		size = 1
	}
	if radius <= 0 {
		radius = 1
	}
	dist := 4.0 * radius
	eye := center.Add(dir.Mul(dist))
	up := V3(0, 1, 0)
	if math.Abs(dir.Y) > 0.99 {
		up = V3(0, 0, 1)
	}
	view := LookAt(eye, center, up)
	proj := Perspective(45, 1, 0.1, dist+2.0*radius)
	depth := make([]float64, size*size)
	for i := range depth {
		depth[i] = 1.0
	}
	return &ShadowMap{
		Size:       size,
		Depth:      depth,
		LightVP:    proj.Mul(view),
		LightDir:   dir,
		Bias:       bias,
		NormalBias: 0,
	}
}

type screenVert struct {
	sx, sy float64
	depth  float64
}

// RenderDepth rasterizes the depth of the given mesh (model space -> world via
// model) into the shadow map. Both triangle windings are rasterized.
func (sm *ShadowMap) RenderDepth(verts []Vertex, indices []int, model Mat4) {
	if sm == nil || len(verts) == 0 {
		return
	}
	if indices == nil {
		indices = make([]int, len(verts))
		for i := range indices {
			indices[i] = i
		}
	}
	size := sm.Size
	for t := 0; t+2 < len(indices); t += 3 {
		var poly []clipVertex
		for k := 0; k < 3; k++ {
			v := verts[indices[t+k]]
			wp := model.TransformPoint(v.Pos)
			poly = append(poly, clipVertex{
				clip:  sm.LightVP.MulVec4(V4(wp.X, wp.Y, wp.Z, 1)),
				world: wp,
			})
		}
		clipped := clipFrustumVerts(poly)
		if len(clipped) < 3 {
			continue
		}
		proj := make([]screenVert, len(clipped))
		for i, cv := range clipped {
			ndcX := cv.clip.X
			ndcY := cv.clip.Y
			ndcZ := cv.clip.Z
			proj[i] = screenVert{
				sx:    (ndcX*0.5 + 0.5) * float64(size),
				sy:    (1.0 - (ndcY*0.5 + 0.5)) * float64(size),
				depth: ndcZ*0.5 + 0.5,
			}
		}
		for i := 1; i+1 < len(proj); i++ {
			sm.rasterDepthTriangle(proj[0], proj[i], proj[i+1])
		}
	}
}

func (sm *ShadowMap) rasterDepthTriangle(a, b, c screenVert) {
	area2 := edge2D(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy)
	if area2 == 0 {
		return
	}
	size := sm.Size
	minX := int(math.Floor(math.Min(a.sx, math.Min(b.sx, c.sx))))
	maxX := int(math.Ceil(math.Max(a.sx, math.Max(b.sx, c.sx))))
	minY := int(math.Floor(math.Min(a.sy, math.Min(b.sy, c.sy))))
	maxY := int(math.Ceil(math.Max(a.sy, math.Max(b.sy, c.sy))))
	if minX < 0 {
		minX = 0
	}
	if minY < 0 {
		minY = 0
	}
	if maxX > size-1 {
		maxX = size - 1
	}
	if maxY > size-1 {
		maxY = size - 1
	}
	for y := minY; y <= maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x <= maxX; x++ {
			px := float64(x) + 0.5
			e0 := edge2D(b.sx, b.sy, c.sx, c.sy, px, py)
			e1 := edge2D(c.sx, c.sy, a.sx, a.sy, px, py)
			e2 := edge2D(a.sx, a.sy, b.sx, b.sy, px, py)
			if area2 < 0 {
				if e0 > 0 || e1 > 0 || e2 > 0 {
					continue
				}
			} else if e0 < 0 || e1 < 0 || e2 < 0 {
				continue
			}
			wA, wB, wC := e0/area2, e1/area2, e2/area2
			depth := wA*a.depth + wB*b.depth + wC*c.depth
			if depth < 0 || depth > 1 {
				continue
			}
			idx := y*size + x
			if depth < sm.Depth[idx] {
				sm.Depth[idx] = depth
			}
		}
	}
}

// Sample returns the shadow visibility (1 = lit, 0 = shadowed) for world point p.
func (sm *ShadowMap) Sample(p Vec3, n Vec3) float64 {
	if sm == nil || len(sm.Depth) == 0 {
		return 1.0
	}
	clip := sm.LightVP.MulVec4(V4(p.X, p.Y, p.Z, 1))
	u := clip.X*0.5 + 0.5
	v := 1.0 - (clip.Y*0.5 + 0.5)
	if u < 0 || u > 1 || v < 0 || v > 1 {
		return 1.0
	}
	ix := clampInt(int(u*float64(sm.Size)), 0, sm.Size-1)
	iy := clampInt(int(v*float64(sm.Size)), 0, sm.Size-1)
	if clip.Z <= sm.Depth[iy*sm.Size+ix] {
		return 1.0
	}
	return 0.0
}
''',
    "smoke_test.go": r'''package raster3d

import (
	"bytes"
	"math"
	"testing"
)

func TestSmokeCameraAndClip(t *testing.T) {
	view := LookAt(V3(0, 2, 5), V3(0, 0, 0), V3(0, 1, 0))
	if got := view.TransformPoint(V3(0, 2, 5)); got.Length() > 1e-9 {
		t.Fatalf("eye should map to origin, got %v", got)
	}
	if got := view.TransformPoint(V3(0, 0, 0)); math.Abs(got.Z+math.Sqrt(29)) > 1e-9 {
		t.Fatalf("target should map to (0,0,-dist), got %v", got)
	}
	proj := Perspective(90, 1, 1, 11)
	cNear := proj.MulVec4(V4(0, 0, -1, 1))
	if math.Abs(cNear.Z/cNear.W+1) > 1e-9 {
		t.Fatalf("near plane should map to NDC z=-1, got %v", cNear.Z/cNear.W)
	}
	cFar := proj.MulVec4(V4(0, 0, -11, 1))
	if math.Abs(cFar.Z/cFar.W-1) > 1e-9 {
		t.Fatalf("far plane should map to NDC z=+1, got %v", cFar.Z/cFar.W)
	}

	// Polygon straddling the near plane must be clipped in homogeneous space.
	poly := []Vec4{V4(-1, -1, -1, 2), V4(1, -1, -1, 2), V4(0, 1, 0, -1)}
	clipped := ClipPolygonNear(poly)
	if len(clipped) < 3 {
		t.Fatalf("near-clipped triangle lost vertices: %v", clipped)
	}
	for _, v := range clipped {
		if v.W <= 0 {
			t.Fatalf("clipped vertex has w=%v <= 0", v.W)
		}
		if v.Z+v.W < -1e-9 {
			t.Fatalf("clipped vertex behind near plane: %v", v)
		}
	}
}

func TestSmokeRasterizeBasic(t *testing.T) {
	cam := NewCamera(V3(0, 0, 0), V3(0, 0, -1), V3(0, 1, 0), 90, 1, 0.1, 100)
	fb := NewFramebuffer(32, 32)
	fb.Clear(V3(0, 0, 0))
	r := NewRenderer(cam, fb)
	r.CullBackface = false
	mat := Material{Emissive: V3(1, 1, 1)}
	verts := []Vertex{
		{Pos: V3(-0.5, -0.5, -1), UV: V2(0, 0)},
		{Pos: V3(0.5, -0.5, -1), UV: V2(1, 0)},
		{Pos: V3(0.0, 0.5, -1), UV: V2(0.5, 1)},
	}
	r.Draw(verts, []int{0, 1, 2}, Identity(), mat)
	if fb.Coverage[16*32+16] == 0 {
		t.Fatalf("triangle center pixel not covered")
	}
	if fb.Coverage[2*32+16] != 0 {
		t.Fatalf("pixel outside triangle was covered")
	}
	if !smokeV3Near(fb.At(16, 16), V3(1, 1, 1), 1e-9) {
		t.Fatalf("emissive triangle pixel = %v, want white", fb.At(16, 16))
	}
	uv := fb.UV[16*32+16]
	if math.Abs(uv.X-0.53125) > 1e-6 || math.Abs(uv.Y-0.46875) > 1e-6 {
		t.Fatalf("center UV = %v, want (0.53125, 0.46875)", uv)
	}

	// Backface culling: reversed winding must disappear when enabled.
	fb.Clear(V3(0, 0, 0))
	r.CullBackface = true
	r.Draw(verts, []int{0, 2, 1}, Identity(), mat)
	for i, c := range fb.Coverage {
		if c != 0 {
			t.Fatalf("back-facing triangle was drawn at pixel %d", i)
		}
	}

	// Z-buffer: nearer triangle wins in either draw order.
	near := []Vertex{
		{Pos: V3(-0.3, -0.3, -1)},
		{Pos: V3(0.3, -0.3, -1)},
		{Pos: V3(0, 0.3, -1)},
	}
	far := []Vertex{
		{Pos: V3(-0.8, -0.8, -3)},
		{Pos: V3(0.8, -0.8, -3)},
		{Pos: V3(0, 0.8, -3)},
	}
	r.CullBackface = false
	for _, swap := range []bool{false, true} {
		fb.Clear(V3(0, 0, 0))
		red := Material{Emissive: V3(1, 0, 0)}
		blue := Material{Emissive: V3(0, 0, 1)}
		if !swap {
			r.Draw(far, []int{0, 1, 2}, Identity(), blue)
			r.Draw(near, []int{0, 1, 2}, Identity(), red)
		} else {
			r.Draw(near, []int{0, 1, 2}, Identity(), red)
			r.Draw(far, []int{0, 1, 2}, Identity(), blue)
		}
		if got := fb.At(16, 16); !smokeV3Near(got, V3(1, 0, 0), 1e-9) {
			t.Fatalf("z-buffer failed (swap=%v): center=%v want red", swap, got)
		}
	}
}

func TestSmokePBRBasics(t *testing.T) {
	f := FresnelSchlick(0.5, V3(0.04, 0.04, 0.04))
	if math.Abs(f.X-0.07) > 1e-9 {
		t.Fatalf("FresnelSchlick(0.5, 0.04) = %v, want 0.07", f.X)
	}
	if got, want := DistributionGGX(1.0, 0.5), 16.0/math.Pi; math.Abs(got-want) > 1e-9 {
		t.Fatalf("DistributionGGX(1, 0.5) = %v, want %v", got, want)
	}
	if got := ToneMapACES(V3(0, 0, 0)); got.LengthSq() != 0 {
		t.Fatalf("ToneMapACES(0) = %v", got)
	}
	if got := LinearToSRGB(V3(1, 1, 1)); math.Abs(got.X-1) > 1e-12 {
		t.Fatalf("LinearToSRGB(1) = %v", got)
	}
	// White dielectric vs white metal energy sanity.
	N := V3(0, 0, 1)
	V := V3(0, 0, 1)
	L := V3(0.5, 0, 0.5).Normalize()
	d := EvaluateBRDF(N, V, L, Material{BaseColor: V3(1, 1, 1), Metallic: 0, Roughness: 0.5})
	m := EvaluateBRDF(N, V, L, Material{BaseColor: V3(1, 1, 1), Metallic: 1, Roughness: 0.5})
	if d.X <= 0 || m.X <= 0 {
		t.Fatalf("BRDF values should be positive: dielectric=%v metal=%v", d, m)
	}
	if d.X > 1.0 || m.X > 1.0 {
		t.Fatalf("BRDF values unexpectedly huge: dielectric=%v metal=%v", d, m)
	}
}

func TestSmokeShadowAndCanonical(t *testing.T) {
	verts, idx := smokeShadowScene()
	sm := NewShadowMap(V3(0, 1, 0), V3(0, 0, 0), 6, 64, 0.001)
	sm.RenderDepth(verts, idx, Identity())
	if got := sm.Sample(V3(2, 0, 0), V3(0, 1, 0)); got < 0.9 {
		t.Fatalf("lit ground sampled shadowed: %v", got)
	}
	if got := sm.Sample(V3(0, 0, 0), V3(0, 1, 0)); got > 0.1 {
		t.Fatalf("shadowed ground sampled lit: %v", got)
	}

	ppm := RenderCanonicalPBR(24, 18)
	if !bytes.HasPrefix(ppm, []byte("P6\n24 18\n255\n")) {
		t.Fatalf("canonical render PPM header wrong: %q", string(ppm[:min(24, len(ppm))]))
	}
	pix := ppm[len("P6\n24 18\n255\n"):]
	if len(pix) != 24*18*3 {
		t.Fatalf("canonical render payload size = %d", len(pix))
	}
	nonDark := 0
	for i := 0; i < len(pix); i += 3 {
		if pix[i]+pix[i+1]+pix[i+2] > 30 {
			nonDark++
		}
	}
	if nonDark < 24*18/2 {
		t.Fatalf("canonical render is nearly blank (%d lit pixels)", nonDark)
	}
}

func smokeV3Near(a, b Vec3, tol float64) bool {
	return math.Abs(a.X-b.X) <= tol && math.Abs(a.Y-b.Y) <= tol && math.Abs(a.Z-b.Z) <= tol
}

func smokeShadowScene() ([]Vertex, []int) {
	verts := []Vertex{
		{Pos: V3(-6, 0, -6), Normal: V3(0, 1, 0)},
		{Pos: V3(-6, 0, 6), Normal: V3(0, 1, 0)},
		{Pos: V3(6, 0, 6), Normal: V3(0, 1, 0)},
		{Pos: V3(6, 0, -6), Normal: V3(0, 1, 0)},
		{Pos: V3(-1, 2, -1), Normal: V3(0, 1, 0)},
		{Pos: V3(-1, 2, 1), Normal: V3(0, 1, 0)},
		{Pos: V3(1, 2, 1), Normal: V3(0, 1, 0)},
		{Pos: V3(1, 2, -1), Normal: V3(0, 1, 0)},
	}
	return verts, []int{0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7}
}
''',
    "ISSUE.md": r'''# pbr_shader_rasterizer — make the `raster3d` software renderer correct

This repository contains a multi-file Go software rasterizer (`module raster3d`, stdlib
only): right-handed camera/projection math, homogeneous frustum clipping, a
perspective-correct z-buffered triangle rasterizer with debug buffers, a Cook-Torrance GGX
PBR shader, and a directional shadow map with 3×3 PCF.

The visible tests (`go test ./...`) fail. Hidden tests check every contract below
directly, including pixel-exact PSNR against a reference render of the fixed canonical
scene. Keep all exported types, functions, methods and struct fields compatible. You may
add unexported helpers. Do not change the canonical scene geometry/camera/lights/materials
in `raster.go`. Standard library only.

Run `go test -race ./...` (must pass without data races and finish quickly).

---

## 1. Math, camera and projections (`math3d.go`, `camera.go`)

* `Mat4` is row-major, column-vector convention: `v' = M * v`. `M.Mul(N)` applies `N`
  first, then `M`. `MulVec4` applies the matrix to a homogeneous vector.
* `LookAt(eye, target, up)` is a **right-handed** view matrix. The camera looks along its
  local **-Z** axis, local +Y is aligned with `up`, local +X is the camera right vector:
  * `forward = normalize(target - eye)`
  * `right = normalize(cross(forward, up))`
  * `trueUp = cross(right, forward)`
  * rows: `[right, -dot(right,eye)]`, `[trueUp, -dot(trueUp,eye)]`, `[-forward, dot(forward,eye)]`, `[0,0,0,1]`.
  In particular `LookAt(eye, target, up)` maps `eye` to the origin and `target` to
  `(0, 0, -|target-eye|)`.
* `Perspective(fovYDeg, aspect, near, far)` is a right-handed OpenGL-style projection:
  `t = 1 / tan(fovYDeg * pi / 360)` (vertical FOV in degrees), with
  * `m[0][0] = t / aspect`, `m[1][1] = t`,
  * `m[2][2] = -(far+near)/(far-near)`, `m[2][3] = -2*far*near/(far-near)`,
  * `m[3][2] = -1`.
  View-space points in front of the camera have negative z. The near plane `z = -near`
  maps to NDC `z = -1`, the far plane `z = -far` maps to NDC `z = +1`, and clip
  coordinates satisfy `-w <= x,y,z <= w`. At the near plane, view point
  `(±tanHalf*aspect*near, ±tanHalf*near, -near)` maps to NDC `(±1, ±1, -1)`.
* `Ortho(left, right, bottom, top, near, far)` maps the view box
  `[left,right] × [bottom,top] × [-far,-near]` to NDC `[-1,1]^3`.
* `Mat4.Inverse()` is a general inverse; `Transpose()` is exact; `NormalMatrix()` returns
  the inverse-transpose of the upper-left 3×3 block.
* `Camera.ViewMatrix()` = `LookAt`; `ProjectionMatrix()` = `Perspective`;
  `ViewProjection()` = `Projection * View` (view first, then projection); `ClipPoint(p)` =
  `ViewProjection * (p,1)`.

---

## 2. Homogeneous clipping (`clip.go`)

All clipping happens in **clip space before perspective division**. Clip planes are
`f(v) >= 0` with `f` linear in homogeneous coordinates.

* `ClipPolygonNear(poly)` is Sutherland-Hodgman against the near plane `z + w >= 0`:
  * both endpoints inside → keep current vertex;
  * inside → outside → emit the edge intersection;
  * outside → inside → emit intersection then current vertex;
  * both outside → emit nothing;
  * edge intersection at parameter `t = f(prev) / (f(prev) - f(cur))`,
    `v = prev + t*(cur - prev)` in clip space (do not divide by w).
  A polygon straddling the near plane gains vertices; vertices with `w <= 0` never
  survive a frustum clip.
* `ClipPolygonFrustum(poly)` clips against all six planes `-w <= x,y,z <= w`
  (near `z+w>=0`, far `w-z>=0`, left `x+w>=0`, right `w-x>=0`, bottom `y+w>=0`,
  top `w-y>=0`) in that order, returning an empty slice when fully outside.
* When clipping a polygon with vertex attributes, interpolate attributes with the same
  clip-space parameter `t` (position, normal and UV are affine along the edge).

---

## 3. Rasterization (`raster.go`)

* Screen mapping from NDC `(x,y,z) ∈ [-1,1]^3`: `sx = (x*0.5+0.5)*Width`,
  `sy = (1 - (y*0.5+0.5))*Height` (y grows downward), `depth = z*0.5+0.5 ∈ [0,1]`
  (0 near, 1 far). Pixel centers are at `(x+0.5, y+0.5)`.
* Screen-space signed area of vertices `p0,p1,p2`:
  `area2 = (p1.x-p0.x)*(p2.y-p0.y) - (p1.y-p0.y)*(p2.x-p0.x)`.
  World-space counter-clockwise (front-facing, viewed from outside) triangles become
  clockwise on the y-down screen: **front-facing means `area2 < 0`**.
* **Backface culling**: when `Renderer.CullBackface` is true, triangles with
  `area2 >= 0` are discarded; when false, both windings are rasterized.
* Inside test uses edge functions `E_i = (b-a) × (p-a)` for edges `a→b`:
  * for `area2 < 0`: inside when `E < 0`, or `E == 0` on a top-left edge;
  * for `area2 > 0`: inside when `E > 0`, or `E == 0` on a top-left edge.
* **Top-left fill rule**: edge `a→b` is top-left when `(a.y == b.y && b.x < a.x) || b.y > a.y`.
  For every edge exactly one of `a→b` / `b→a` is top-left, so adjacent triangles sharing an
  edge tile pixels with zero cracks and zero double-coverage.
* **Depth test**: `Renderer.Framebuffer.Depth` is cleared to 1.0; a fragment with depth
  `d` in `[0,1)` passes when `d <= Depth[idx]` (LESS_EQUAL) and writes `Depth[idx] = d`.
  The top-left rule guarantees shared edges write only once even on exact depth ties.
  `Coverage[idx]` is incremented exactly once per fragment that passes the depth test
  (used to detect seams/cracks).
* **Perspective-correct interpolation**: with screen barycentrics `wA,wB,wC` and clip-space
  reciprocal weights `invW_i = 1 / clip.W_i`:
  `b_i = (w_i * invW_i) / Σ_j (w_j * invW_j)`.
  Interpolate world position, normal and UV with `b_i`; normalize the normal. `Depth` is
  interpolated linearly in screen space (`wA*dA + wB*dB + wC*dC`).
* `Framebuffer` debug buffers record the winning fragment: `UV`, normalized world-space
  `Normal`, `Depth`, `Coverage`, linear `Color` (row-major, y=0 top).
  `NewFramebuffer` initializes all depths to 1.0; `Clear(color)` resets color to `color`,
  depth to 1.0, UV/normal to zero and coverage to 0.
* `Draw(verts, indices, model, mat)` transforms `Pos` by `model` and normals by the model's
  normal matrix (inverse-transpose) into world space, clips the triangle against the full
  frustum in clip space, divides by `w`, fan-triangulates the clipped polygon, and
  rasterizes with the rules above. Shading uses the world position normal, normal flipped
  toward the view vector `V = normalize(Camera.Position - P)` for two-sided lighting.

---

## 4. PBR shading and tone mapping (`pbr.go`)

* `FresnelSchlick(cosTheta, F0) = F0 + (1-F0) * (1 - clamp01(cosTheta))^5` per channel.
* `DistributionGGX(NdotH, roughness)` (roughness clamped to `[0.04, 1]`):
  `a = r²`, `a2 = a²`, `D = a2 / (π * (NdotH²*(a2-1) + 1)²)`; zero when `NdotH <= 0`.
* `GeometrySchlickGGX(NdotX, roughness)` (same roughness clamp):
  `k = (r+1)² / 8`, `G1 = NdotX / (NdotX*(1-k) + k)`; zero when `NdotX <= 0`.
  `GeometrySmith(NdotV, NdotL, r) = G1(NdotV) * G1(NdotL)`.
* `EvaluateBRDF(N, V, L, mat)` returns the Cook-Torrance BRDF **without** the `NdotL`
  factor. For unit `N, V, L` with `NdotV > 0` and `NdotL > 0`:
  * `F0 = mix((0.04,0.04,0.04), BaseColor, clamp01(Metallic))`
  * `H = normalize(V + L)`, `F = FresnelSchlick(max(dot(V,H),0), F0)`
  * `D = DistributionGGX(max(dot(N,H),0), Roughness)`,
    `G = GeometrySmith(NdotV, NdotL, Roughness)`
  * `diffuse = (1 - F) * (1 - Metallic) * BaseColor / π`
  * `specular = D * G * F / (4 * NdotV * NdotL)`
  * result = `diffuse + specular`; return zero if `NdotV <= 0` or `NdotL <= 0`.
  The BRDF is reciprocal in `V` and `L`.
* `DirectLight(N, V, L, mat, light, shadow)` =
  `EvaluateBRDF(N,V,L,mat) * max(dot(N,L),0) * light.Color * light.Intensity * clamp01(shadow)`;
  zero when `dot(N,L) <= 0`.
* Pixel shading: `out = mat.Emissive`; for each `Renderer.Lights` add `DirectLight` with
  `L = normalize(light.Direction)` (Direction points toward the light). If `Shadow != nil`
  and `i == 0`, multiply the shadow factor by `Shadow.Sample(P, N)`. Add ambient
  `mat.BaseColor * (1 - clamp01(Metallic)) * Renderer.Ambient`.
* `ToneMapACES(c)` clamps negative/NaN to 0 and applies the Narkowicz ACES fit per channel:
  `x' = clamp((x*(2.51*x + 0.03)) / (x*(2.43*x + 0.59) + 0.14), 0, 1)`.
* `LinearToSRGB(c)` clamps to `[0,1]` then applies exact sRGB:
  `12.92*x` for `x <= 0.0031308`, else `1.055*x^(1/2.4) - 0.055`.
* `Framebuffer.EncodePPM(exposure)` writes binary `P6`: header `P6\n<W> <H>\n255\n`,
  then per pixel `round(255 * LinearToSRGB(ToneMapACES(linear * exposure)))` per channel
  (exposure <= 0 → 1).

---

## 5. Shadow map (`shadow.go`)

* `NewShadowMap(lightDir, center, radius, size, bias)` builds an **orthographic** light
  camera:
  * `dir = normalize(lightDir)` (toward the light), eye = `center + dir*4*radius`,
    up = `(0,1,0)` unless `|dir.Y| > 0.99`, then `(0,0,1)`;
  * `LightVP = Ortho(-radius, radius, -radius, radius, 0.1, 4*radius + 2*radius) * LookAt(eye, center, up)`;
  * `Depth` is `size*size`, cleared to 1.0; `Bias = bias` (depth units);
    `NormalBias = 1.5 * (2*radius / size)` (world units).
* `RenderDepth(verts, indices, model)` rasterizes world-space triangle depth into the
  shadow map using the same homogeneous clipping, perspective divide (`clip/w` → NDC →
  screen `sx=(ndcX*0.5+0.5)*size`, `sy=(1-(ndcY*0.5+0.5))*size`, `depth=ndcZ*0.5+0.5`),
  top-left fill rule and z-buffer (`depth < Depth[idx]`), for **both** triangle windings.
* `Sample(p, n)` returns shadow visibility in `[0,1]` with 3×3 PCF:
  1. `q = p + normalize(n) * NormalBias` (if `n` is non-zero);
  2. `clip = LightVP * (q,1)`; if `clip.W <= 0` or any NDC coordinate outside `[-1,1]`,
     return 1.0; else `ndc = clip.xyz / clip.W`;
  3. `depth = ndc.z*0.5 + 0.5 - Bias`;
  4. `u = ndc.x*0.5 + 0.5`, `v = 1 - (ndc.y*0.5 + 0.5)`;
     `baseX = floor(u*size)`, `baseY = floor(v*size)`;
  5. average 9 taps `(baseX+dx, baseY+dy)` for `dx,dy ∈ {-1,0,1}`, each index clamped to
     `[0,size-1]`; a tap contributes 1 when `depth <= Depth[ty*size+tx]`, else 0.
  This prevents shadow acne (normal offset + depth bias) without detaching contact shadows,
  and produces soft fractional visibility (multiples of 1/9) across shadow edges.

---

## 6. Canonical PBR scene

`RenderCanonicalPBR(width, height)` renders the fixed scene defined in `raster.go`
(ground quad, rotated dielectric box, metallic sphere, small dielectric sphere, two
directional lights, ambient, 128² shadow map for the primary light, ACES + sRGB PPM). The
hidden grader renders 64×48 and requires PSNR ≥ 32 dB against the reference image.

---

## Verification

`go test -race ./...` fails on the starter. Hidden tests cover camera/projection
invariants, homogeneous near-plane/frustum clipping, perspective-correct UV, top-left
coverage + culling + z-buffer, exact GGX/Smith/Fresnel BRDF values, reciprocity and
hemispherical energy bounds, ACES/sRGB/PPM encoding, shadow bias/acne/PCF contracts, and
PSNR of the canonical render.
''',
}

_T2_ORACLE: dict[str, str] = {
    "math3d.go": r'''package raster3d

import "math"

// Vec2 is a 2D vector.
type Vec2 struct{ X, Y float64 }

// Vec3 is a 3D vector.
type Vec3 struct{ X, Y, Z float64 }

// Vec4 is a homogeneous 4D vector.
type Vec4 struct{ X, Y, Z, W float64 }

func V2(x, y float64) Vec2       { return Vec2{x, y} }
func V3(x, y, z float64) Vec3    { return Vec3{x, y, z} }
func V4(x, y, z, w float64) Vec4 { return Vec4{x, y, z, w} }

func (a Vec2) Add(b Vec2) Vec2    { return Vec2{a.X + b.X, a.Y + b.Y} }
func (a Vec2) Sub(b Vec2) Vec2    { return Vec2{a.X - b.X, a.Y - b.Y} }
func (a Vec2) Mul(s float64) Vec2 { return Vec2{a.X * s, a.Y * s} }

func (a Vec3) Add(b Vec3) Vec3    { return Vec3{a.X + b.X, a.Y + b.Y, a.Z + b.Z} }
func (a Vec3) Sub(b Vec3) Vec3    { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func (a Vec3) Mul(s float64) Vec3 { return Vec3{a.X * s, a.Y * s, a.Z * s} }
func (a Vec3) Div(s float64) Vec3 { return Vec3{a.X / s, a.Y / s, a.Z / s} }
func (a Vec3) MulV(b Vec3) Vec3   { return Vec3{a.X * b.X, a.Y * b.Y, a.Z * b.Z} }
func (a Vec3) Neg() Vec3          { return Vec3{-a.X, -a.Y, -a.Z} }
func (a Vec3) Dot(b Vec3) float64 { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }

func (a Vec3) Cross(b Vec3) Vec3 {
	return Vec3{
		a.Y*b.Z - a.Z*b.Y,
		a.Z*b.X - a.X*b.Z,
		a.X*b.Y - a.Y*b.X,
	}
}

func (a Vec3) LengthSq() float64 { return a.Dot(a) }
func (a Vec3) Length() float64   { return math.Sqrt(a.LengthSq()) }

func (a Vec3) Normalize() Vec3 {
	l := a.Length()
	if l == 0 {
		return Vec3{}
	}
	return a.Div(l)
}

func (a Vec3) Abs() Vec3 {
	return Vec3{math.Abs(a.X), math.Abs(a.Y), math.Abs(a.Z)}
}

func (a Vec4) Add(b Vec4) Vec4    { return Vec4{a.X + b.X, a.Y + b.Y, a.Z + b.Z, a.W + b.W} }
func (a Vec4) Sub(b Vec4) Vec4    { return Vec4{a.X - b.X, a.Y - b.Y, a.Z - b.Z, a.W - b.W} }
func (a Vec4) Mul(s float64) Vec4 { return Vec4{a.X * s, a.Y * s, a.Z * s, a.W * s} }
func (a Vec4) XYZ() Vec3          { return Vec3{a.X, a.Y, a.Z} }

// Mat3 is a 3x3 matrix stored row-major.
type Mat3 [3][3]float64

func (m Mat3) MulVec(v Vec3) Vec3 {
	return Vec3{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z,
	}
}

// Mat4 is a 4x4 matrix stored row-major and applied to column vectors: v' = M * v.
type Mat4 [4][4]float64

func Identity() Mat4 {
	var m Mat4
	m[0][0], m[1][1], m[2][2], m[3][3] = 1, 1, 1, 1
	return m
}

func Translation(x, y, z float64) Mat4 {
	m := Identity()
	m[0][3], m[1][3], m[2][3] = x, y, z
	return m
}

func Scaling(x, y, z float64) Mat4 {
	m := Identity()
	m[0][0], m[1][1], m[2][2] = x, y, z
	return m
}

func RotationX(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[1][1], m[1][2] = c, -s
	m[2][1], m[2][2] = s, c
	return m
}

func RotationY(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][2] = c, s
	m[2][0], m[2][2] = -s, c
	return m
}

func RotationZ(a float64) Mat4 {
	c, s := math.Cos(a), math.Sin(a)
	m := Identity()
	m[0][0], m[0][1] = c, -s
	m[1][0], m[1][1] = s, c
	return m
}

// Mul returns m * n (n is applied first, then m).
func (m Mat4) Mul(n Mat4) Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			var s float64
			for k := 0; k < 4; k++ {
				s += m[r][k] * n[k][c]
			}
			out[r][c] = s
		}
	}
	return out
}

func (m Mat4) MulVec4(v Vec4) Vec4 {
	return Vec4{
		m[0][0]*v.X + m[0][1]*v.Y + m[0][2]*v.Z + m[0][3]*v.W,
		m[1][0]*v.X + m[1][1]*v.Y + m[1][2]*v.Z + m[1][3]*v.W,
		m[2][0]*v.X + m[2][1]*v.Y + m[2][2]*v.Z + m[2][3]*v.W,
		m[3][0]*v.X + m[3][1]*v.Y + m[3][2]*v.Z + m[3][3]*v.W,
	}
}

func (m Mat4) TransformPoint(p Vec3) Vec3 {
	v := m.MulVec4(Vec4{p.X, p.Y, p.Z, 1})
	if v.W != 0 && v.W != 1 {
		return Vec3{v.X / v.W, v.Y / v.W, v.Z / v.W}
	}
	return Vec3{v.X, v.Y, v.Z}
}

func (m Mat4) TransformDir(d Vec3) Vec3 {
	v := m.MulVec4(Vec4{d.X, d.Y, d.Z, 0})
	return Vec3{v.X, v.Y, v.Z}
}

func (m Mat4) Transpose() Mat4 {
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = m[c][r]
		}
	}
	return out
}

// Inverse returns the general 4x4 matrix inverse via Gauss-Jordan elimination.
func (m Mat4) Inverse() Mat4 {
	var a [4][8]float64
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			a[r][c] = m[r][c]
		}
		a[r][4+r] = 1
	}
	for col := 0; col < 4; col++ {
		pivot := col
		for r := col + 1; r < 4; r++ {
			if math.Abs(a[r][col]) > math.Abs(a[pivot][col]) {
				pivot = r
			}
		}
		if math.Abs(a[pivot][col]) < 1e-15 {
			return Identity()
		}
		a[col], a[pivot] = a[pivot], a[col]
		div := a[col][col]
		for c := 0; c < 8; c++ {
			a[col][c] /= div
		}
		for r := 0; r < 4; r++ {
			if r == col {
				continue
			}
			f := a[r][col]
			if f == 0 {
				continue
			}
			for c := 0; c < 8; c++ {
				a[r][c] -= f * a[col][c]
			}
		}
	}
	var out Mat4
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			out[r][c] = a[r][4+c]
		}
	}
	return out
}

// NormalMatrix returns the inverse-transpose of the upper-left 3x3 block.
func (m Mat4) NormalMatrix() Mat3 {
	inv := m.Inverse()
	var n Mat3
	for r := 0; r < 3; r++ {
		for c := 0; c < 3; c++ {
			n[r][c] = inv[c][r]
		}
	}
	return n
}

// LookAt returns a right-handed view matrix: the camera looks down its local -Z
// axis, local +Y is aligned with `up`, and local +X is the camera right vector.
func LookAt(eye, target, up Vec3) Mat4 {
	f := target.Sub(eye).Normalize()
	s := f.Cross(up).Normalize()
	u := s.Cross(f)
	var m Mat4
	m[0][0], m[0][1], m[0][2], m[0][3] = s.X, s.Y, s.Z, -s.Dot(eye)
	m[1][0], m[1][1], m[1][2], m[1][3] = u.X, u.Y, u.Z, -u.Dot(eye)
	m[2][0], m[2][1], m[2][2], m[2][3] = -f.X, -f.Y, -f.Z, f.Dot(eye)
	m[3][3] = 1
	return m
}

// Perspective returns a right-handed OpenGL-style perspective projection.
// fovYDeg is the vertical field of view in degrees. View-space points in front of
// the camera have negative z; the near plane z=-near maps to NDC z=-1 and the far
// plane z=-far maps to NDC z=+1. Clip coordinates satisfy -w <= x,y,z <= w.
func Perspective(fovYDeg, aspect, near, far float64) Mat4 {
	t := 1.0 / math.Tan(fovYDeg*math.Pi/360.0)
	var m Mat4
	m[0][0] = t / aspect
	m[1][1] = t
	m[2][2] = -(far + near) / (far - near)
	m[2][3] = -2 * far * near / (far - near)
	m[3][2] = -1
	return m
}

// Ortho returns a right-handed orthographic projection mapping view-space
// [left,right] x [bottom,top] x [-far,-near] to NDC [-1,1]^3.
func Ortho(left, right, bottom, top, near, far float64) Mat4 {
	var m Mat4
	m[0][0] = 2 / (right - left)
	m[1][1] = 2 / (top - bottom)
	m[2][2] = -2 / (far - near)
	m[0][3] = -(right + left) / (right - left)
	m[1][3] = -(top + bottom) / (top - bottom)
	m[2][3] = -(far + near) / (far - near)
	m[3][3] = 1
	return m
}
''',
    "camera.go": r'''package raster3d

// Camera is a perspective pinhole camera with a right-handed view convention.
type Camera struct {
	Position Vec3
	Target   Vec3
	Up       Vec3
	FOVY     float64 // vertical field of view in degrees
	Aspect   float64
	Near     float64
	Far      float64
}

func NewCamera(pos, target, up Vec3, fovYDeg, aspect, near, far float64) Camera {
	return Camera{
		Position: pos,
		Target:   target,
		Up:       up,
		FOVY:     fovYDeg,
		Aspect:   aspect,
		Near:     near,
		Far:      far,
	}
}

func (c Camera) ViewMatrix() Mat4       { return LookAt(c.Position, c.Target, c.Up) }
func (c Camera) ProjectionMatrix() Mat4 { return Perspective(c.FOVY, c.Aspect, c.Near, c.Far) }

// ViewProjection returns Projection * View (view first, then projection).
func (c Camera) ViewProjection() Mat4 {
	return c.ProjectionMatrix().Mul(c.ViewMatrix())
}

// ClipPoint transforms a world-space point to homogeneous clip space.
func (c Camera) ClipPoint(p Vec3) Vec4 {
	return c.ViewProjection().MulVec4(Vec4{p.X, p.Y, p.Z, 1})
}
''',
    "clip.go": r'''package raster3d

// clipPolygonPlane performs Sutherland-Hodgman clipping of a homogeneous
// clip-space polygon against the half-space f(v) >= 0, where f is linear in the
// homogeneous coordinates (a clip plane a*x + b*y + c*z + d*w >= 0).
// Intersections are computed in clip space before perspective division.
func clipPolygonPlane(poly []Vec4, f func(Vec4) float64) []Vec4 {
	if len(poly) == 0 {
		return nil
	}
	out := make([]Vec4, 0, len(poly)+1)
	prev := poly[len(poly)-1]
	fPrev := f(prev)
	for _, cur := range poly {
		fCur := f(cur)
		prevIn := fPrev >= 0
		curIn := fCur >= 0
		if prevIn != curIn {
			t := fPrev / (fPrev - fCur)
			out = append(out, prev.Add(cur.Sub(prev).Mul(t)))
		}
		if curIn {
			out = append(out, cur)
		}
		prev, fPrev = cur, fCur
	}
	return out
}

// ClipPolygonNear clips a homogeneous clip-space polygon against the near plane
// z + w >= 0 (the near plane in OpenGL-style clip space). Clipping happens
// before perspective division: no vertex with w <= 0 survives.
func ClipPolygonNear(poly []Vec4) []Vec4 {
	return clipPolygonPlane(poly, func(v Vec4) float64 { return v.Z + v.W })
}

// ClipPolygonFrustum clips a homogeneous clip-space polygon against all six
// frustum planes: -w <= x,y,z <= w.
func ClipPolygonFrustum(poly []Vec4) []Vec4 {
	p := poly
	planes := []func(Vec4) float64{
		func(v Vec4) float64 { return v.Z + v.W }, // near: z >= -w
		func(v Vec4) float64 { return v.W - v.Z }, // far: z <= w
		func(v Vec4) float64 { return v.X + v.W }, // left: x >= -w
		func(v Vec4) float64 { return v.W - v.X }, // right: x <= w
		func(v Vec4) float64 { return v.Y + v.W }, // bottom: y >= -w
		func(v Vec4) float64 { return v.W - v.Y }, // top: y <= w
	}
	for _, f := range planes {
		p = clipPolygonPlane(p, f)
		if len(p) == 0 {
			return nil
		}
	}
	return p
}
''',
    "raster.go": r'''package raster3d

import (
	"bytes"
	"fmt"
	"math"
)

// Vertex is a model-space mesh vertex.
type Vertex struct {
	Pos    Vec3
	Normal Vec3
	UV     Vec2
}

// Framebuffer holds linear RGB color plus debug buffers for the winning fragment
// at each pixel. Depth is cleared to 1.0 (far); 0.0 is the near plane.
type Framebuffer struct {
	Width, Height int
	Color         []Vec3    // linear RGB
	Depth         []float64 // [0,1], smaller is closer
	UV            []Vec2    // perspective-correct interpolated UV
	Normal        []Vec3    // normalized world-space shading normal
	Coverage      []int     // number of fragments written to each pixel
}

func NewFramebuffer(width, height int) *Framebuffer {
	n := width * height
	fb := &Framebuffer{
		Width:    width,
		Height:   height,
		Color:    make([]Vec3, n),
		Depth:    make([]float64, n),
		UV:       make([]Vec2, n),
		Normal:   make([]Vec3, n),
		Coverage: make([]int, n),
	}
	for i := range fb.Depth {
		fb.Depth[i] = 1.0
	}
	return fb
}

func (fb *Framebuffer) Clear(color Vec3) {
	for i := range fb.Color {
		fb.Color[i] = color
		fb.Depth[i] = 1.0
		fb.UV[i] = Vec2{}
		fb.Normal[i] = Vec3{}
		fb.Coverage[i] = 0
	}
}

func (fb *Framebuffer) At(x, y int) Vec3 { return fb.Color[y*fb.Width+x] }

// EncodePPM encodes the framebuffer as binary P6 PPM, applying exposure, ACES
// tone mapping and the sRGB transfer curve.
func (fb *Framebuffer) EncodePPM(exposure float64) []byte {
	if exposure <= 0 {
		exposure = 1.0
	}
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "P6\n%d %d\n255\n", fb.Width, fb.Height)
	out := make([]byte, 0, len(fb.Color)*3)
	toByte := func(x float64) byte {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		if x >= 1 {
			return 255
		}
		return byte(x*255.0 + 0.5)
	}
	for _, c := range fb.Color {
		s := LinearToSRGB(ToneMapACES(c.Mul(exposure)))
		out = append(out, toByte(s.X), toByte(s.Y), toByte(s.Z))
	}
	buf.Write(out)
	return buf.Bytes()
}

// Renderer draws indexed triangle meshes into a framebuffer.
// If Shadow is non-nil, its visibility multiplies Lights[0] (the primary light);
// remaining lights are unshadowed.
type Renderer struct {
	Camera       Camera
	FB           *Framebuffer
	Lights       []DirectionalLight
	Ambient      Vec3
	Shadow       *ShadowMap
	CullBackface bool
	Exposure     float64
}

func NewRenderer(cam Camera, fb *Framebuffer) *Renderer {
	return &Renderer{Camera: cam, FB: fb, Exposure: 1.0}
}

type clipVertex struct {
	clip  Vec4
	world Vec3
	norm  Vec3
	uv    Vec2

	sx, sy, depth, invW float64
}

func clampInt(x, lo, hi int) int {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

// edge2D returns the signed edge function (b-a) x (p-a) in screen space.
func edge2D(ax, ay, bx, by, px, py float64) float64 {
	return (bx-ax)*(py-ay) - (by-ay)*(px-ax)
}

// isTopLeft reports whether edge a->b is a top or left edge under the fill rule.
func isTopLeft(ax, ay, bx, by float64) bool {
	return (ay == by && bx < ax) || by > ay
}

// insideEdge applies the inside test with the top-left tie-breaking rule.
// area2 is the signed screen-space area of the triangle (negative = front-facing).
func insideEdge(e, area2, ax, ay, bx, by float64) bool {
	if area2 < 0 {
		return e < 0 || (e == 0 && isTopLeft(ax, ay, bx, by))
	}
	return e > 0 || (e == 0 && isTopLeft(ax, ay, bx, by))
}

func lerpClipVertex(a, b clipVertex, t float64) clipVertex {
	return clipVertex{
		clip:  a.clip.Add(b.clip.Sub(a.clip).Mul(t)),
		world: a.world.Add(b.world.Sub(a.world).Mul(t)),
		norm:  a.norm.Add(b.norm.Sub(a.norm).Mul(t)),
		uv:    a.uv.Add(b.uv.Sub(a.uv).Mul(t)),
	}
}

func clipVertsPlane(poly []clipVertex, f func(Vec4) float64) []clipVertex {
	if len(poly) == 0 {
		return nil
	}
	out := make([]clipVertex, 0, len(poly)+1)
	prev := poly[len(poly)-1]
	fPrev := f(prev.clip)
	for _, cur := range poly {
		fCur := f(cur.clip)
		prevIn := fPrev >= 0
		curIn := fCur >= 0
		if prevIn != curIn {
			t := fPrev / (fPrev - fCur)
			out = append(out, lerpClipVertex(prev, cur, t))
		}
		if curIn {
			out = append(out, cur)
		}
		prev, fPrev = cur, fCur
	}
	return out
}

func clipFrustumVerts(poly []clipVertex) []clipVertex {
	p := poly
	planes := []func(Vec4) float64{
		func(v Vec4) float64 { return v.Z + v.W },
		func(v Vec4) float64 { return v.W - v.Z },
		func(v Vec4) float64 { return v.X + v.W },
		func(v Vec4) float64 { return v.W - v.X },
		func(v Vec4) float64 { return v.Y + v.W },
		func(v Vec4) float64 { return v.W - v.Y },
	}
	for _, f := range planes {
		p = clipVertsPlane(p, f)
		if len(p) == 0 {
			return nil
		}
	}
	return p
}

// Draw rasterizes the indexed triangles of verts transformed by model, shaded
// with mat. World-space positions and inverse-transpose-transformed normals are
// clipped in homogeneous clip space, perspective-divided, fill-ruled, depth
// tested, and perspective-correctly interpolated before shading.
func (r *Renderer) Draw(verts []Vertex, indices []int, model Mat4, mat Material) {
	if r == nil || r.FB == nil || r.Camera.Far <= r.Camera.Near || len(verts) == 0 {
		return
	}
	fb := r.FB
	if indices == nil {
		indices = make([]int, len(verts))
		for i := range indices {
			indices[i] = i
		}
	}
	vp := r.Camera.ViewProjection()
	nrmMat := model.NormalMatrix()
	for t := 0; t+2 < len(indices); t += 3 {
		var poly [3]clipVertex
		valid := true
		for k := 0; k < 3; k++ {
			vi := indices[t+k]
			if vi < 0 || vi >= len(verts) {
				valid = false
				break
			}
			v := verts[vi]
			wp := model.TransformPoint(v.Pos)
			wn := nrmMat.MulVec(v.Normal)
			poly[k] = clipVertex{
				clip:  vp.MulVec4(V4(wp.X, wp.Y, wp.Z, 1)),
				world: wp,
				norm:  wn,
				uv:    v.UV,
			}
		}
		if !valid {
			continue
		}
		clipped := clipFrustumVerts(poly[:])
		if len(clipped) < 3 {
			continue
		}
		for i := range clipped {
			w := clipped[i].clip.W
			if w <= 1e-12 {
				w = 1e-12
			}
			invW := 1.0 / w
			ndcX := clipped[i].clip.X * invW
			ndcY := clipped[i].clip.Y * invW
			ndcZ := clipped[i].clip.Z * invW
			clipped[i].sx = (ndcX*0.5 + 0.5) * float64(fb.Width)
			clipped[i].sy = (1.0 - (ndcY*0.5 + 0.5)) * float64(fb.Height)
			clipped[i].depth = ndcZ*0.5 + 0.5
			clipped[i].invW = invW
		}
		for i := 1; i+1 < len(clipped); i++ {
			r.rasterTriangle(clipped[0], clipped[i], clipped[i+1], mat)
		}
	}
}

func (r *Renderer) rasterTriangle(a, b, c clipVertex, mat Material) {
	fb := r.FB
	area2 := edge2D(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy)
	if area2 == 0 || math.IsNaN(area2) {
		return
	}
	// World-space CCW triangles become clockwise (negative area) on the y-down
	// screen; negative area is front-facing.
	if r.CullBackface && area2 >= 0 {
		return
	}
	minX := int(math.Floor(math.Min(a.sx, math.Min(b.sx, c.sx))))
	maxX := int(math.Ceil(math.Max(a.sx, math.Max(b.sx, c.sx))))
	minY := int(math.Floor(math.Min(a.sy, math.Min(b.sy, c.sy))))
	maxY := int(math.Ceil(math.Max(a.sy, math.Max(b.sy, c.sy))))
	if minX < 0 {
		minX = 0
	}
	if minY < 0 {
		minY = 0
	}
	if maxX > fb.Width-1 {
		maxX = fb.Width - 1
	}
	if maxY > fb.Height-1 {
		maxY = fb.Height - 1
	}
	for y := minY; y <= maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x <= maxX; x++ {
			px := float64(x) + 0.5
			e0 := edge2D(b.sx, b.sy, c.sx, c.sy, px, py)
			e1 := edge2D(c.sx, c.sy, a.sx, a.sy, px, py)
			e2 := edge2D(a.sx, a.sy, b.sx, b.sy, px, py)
			if !insideEdge(e0, area2, b.sx, b.sy, c.sx, c.sy) ||
				!insideEdge(e1, area2, c.sx, c.sy, a.sx, a.sy) ||
				!insideEdge(e2, area2, a.sx, a.sy, b.sx, b.sy) {
				continue
			}
			wA, wB, wC := e0/area2, e1/area2, e2/area2
			depth := wA*a.depth + wB*b.depth + wC*c.depth
			if depth < 0 || depth >= 1.0 || math.IsNaN(depth) {
				continue
			}
			idx := y*fb.Width + x
			// Depth test: LESS_EQUAL; the top-left rule guarantees shared edges
			// write only once even when depths are exactly equal.
			if depth > fb.Depth[idx] {
				continue
			}
			iwA := wA * a.invW
			iwB := wB * b.invW
			iwC := wC * c.invW
			denom := iwA + iwB + iwC
			if denom <= 0 {
				continue
			}
			pA, pB, pC := iwA/denom, iwB/denom, iwC/denom
			wp := a.world.Mul(pA).Add(b.world.Mul(pB)).Add(c.world.Mul(pC))
			nn := a.norm.Mul(pA).Add(b.norm.Mul(pB)).Add(c.norm.Mul(pC))
			uv := a.uv.Mul(pA).Add(b.uv.Mul(pB)).Add(c.uv.Mul(pC))

			fb.Depth[idx] = depth
			fb.UV[idx] = uv
			if nn.LengthSq() > 0 {
				fb.Normal[idx] = nn.Normalize()
			} else {
				fb.Normal[idx] = Vec3{}
			}
			fb.Coverage[idx]++
			fb.Color[idx] = r.shadePixel(wp, nn, mat)
		}
	}
}

func (r *Renderer) shadePixel(p, n Vec3, mat Material) Vec3 {
	V := r.Camera.Position.Sub(p).Normalize()
	N := n.Normalize()
	if N.LengthSq() == 0 {
		N = V
	}
	if N.Dot(V) < 0 {
		N = N.Neg()
	}
	out := mat.Emissive
	for i, l := range r.Lights {
		L := l.Direction.Normalize()
		sh := 1.0
		if i == 0 && r.Shadow != nil {
			sh = r.Shadow.Sample(p, N)
		}
		out = out.Add(DirectLight(N, V, L, mat, l, sh))
	}
	if r.Ambient.LengthSq() > 0 {
		kD := 1.0 - clamp01(mat.Metallic)
		out = out.Add(mat.BaseColor.Mul(kD).MulV(r.Ambient))
	}
	return out
}

// -----------------------------------------------------------------------------
// Canonical PBR scene (fixed geometry, camera and lighting)
// -----------------------------------------------------------------------------

type sceneItem struct {
	verts   []Vertex
	indices []int
	model   Mat4
	mat     Material
}

func makeGroundQuad(half float64) ([]Vertex, []int) {
	h := half
	verts := []Vertex{
		{Pos: V3(-h, 0, -h), Normal: V3(0, 1, 0), UV: V2(0, 0)},
		{Pos: V3(-h, 0, h), Normal: V3(0, 1, 0), UV: V2(0, 1)},
		{Pos: V3(h, 0, h), Normal: V3(0, 1, 0), UV: V2(1, 1)},
		{Pos: V3(h, 0, -h), Normal: V3(0, 1, 0), UV: V2(1, 0)},
	}
	return verts, []int{0, 1, 2, 0, 2, 3}
}

func makeCube() ([]Vertex, []int) {
	type face struct {
		n              Vec3
		c0, c1, c2, c3 Vec3
	}
	h := 0.5
	faces := []face{
		{V3(1, 0, 0), V3(h, -h, -h), V3(h, h, -h), V3(h, h, h), V3(h, -h, h)},
		{V3(-1, 0, 0), V3(-h, -h, h), V3(-h, h, h), V3(-h, h, -h), V3(-h, -h, -h)},
		{V3(0, 1, 0), V3(-h, h, -h), V3(-h, h, h), V3(h, h, h), V3(h, h, -h)},
		{V3(0, -1, 0), V3(-h, -h, -h), V3(h, -h, -h), V3(h, -h, h), V3(-h, -h, h)},
		{V3(0, 0, 1), V3(-h, -h, h), V3(h, -h, h), V3(h, h, h), V3(-h, h, h)},
		{V3(0, 0, -1), V3(h, -h, -h), V3(-h, -h, -h), V3(-h, h, -h), V3(h, h, -h)},
	}
	uvs := [4]Vec2{V2(0, 0), V2(1, 0), V2(1, 1), V2(0, 1)}
	var verts []Vertex
	var indices []int
	for _, f := range faces {
		base := len(verts)
		cs := [4]Vec3{f.c0, f.c1, f.c2, f.c3}
		for i := 0; i < 4; i++ {
			verts = append(verts, Vertex{Pos: cs[i], Normal: f.n, UV: uvs[i]})
		}
		indices = append(indices, base, base+1, base+2, base, base+2, base+3)
	}
	return verts, indices
}

// makeSphere builds a unit UV sphere centered at the origin with smooth outward
// normals and outward (CCW) winding.
func makeSphere(slices, stacks int) ([]Vertex, []int) {
	if slices < 3 {
		slices = 3
	}
	if stacks < 2 {
		stacks = 2
	}
	var verts []Vertex
	var indices []int
	dir := func(theta, phi float64) Vec3 {
		st := math.Sin(theta)
		return V3(st*math.Cos(phi), math.Cos(theta), st*math.Sin(phi))
	}
	for i := 0; i <= stacks; i++ {
		theta := math.Pi * float64(i) / float64(stacks)
		for j := 0; j <= slices; j++ {
			phi := 2 * math.Pi * float64(j) / float64(slices)
			d := dir(theta, phi)
			verts = append(verts, Vertex{
				Pos:    d,
				Normal: d,
				UV:     V2(float64(j)/float64(slices), float64(i)/float64(stacks)),
			})
		}
	}
	row := slices + 1
	for i := 0; i < stacks; i++ {
		for j := 0; j < slices; j++ {
			a := i*row + j
			b := (i+1)*row + j
			c := (i+1)*row + j + 1
			d := i*row + j + 1
			if i != 0 {
				indices = append(indices, a, c, b)
			}
			if i != stacks-1 {
				indices = append(indices, a, d, c)
			}
		}
	}
	return verts, indices
}

func buildCanonicalPBR(width, height int) (*Renderer, []sceneItem) {
	aspect := float64(width) / float64(height)
	cam := NewCamera(V3(3.2, 2.4, 4.6), V3(0, 0.7, 0), V3(0, 1, 0), 38, aspect, 0.1, 50)
	fb := NewFramebuffer(width, height)
	fb.Clear(V3(0.05, 0.07, 0.10))

	groundVerts, groundIdx := makeGroundQuad(6.0)
	groundMat := Material{BaseColor: V3(0.55, 0.57, 0.60), Metallic: 0, Roughness: 0.85}

	cubeVerts, cubeIdx := makeCube()
	boxModel := Translation(1.25, 0.47, -0.35).Mul(RotationY(0.6)).Mul(RotationX(0.2)).Mul(Scaling(0.85, 0.84, 0.65))
	boxMat := Material{BaseColor: V3(0.85, 0.30, 0.18), Metallic: 0.0, Roughness: 0.38}

	sphereVerts, sphereIdx := makeSphere(24, 16)
	sphereModel := Translation(-0.95, 0.66, 0.35).Mul(Scaling(0.66, 0.66, 0.66))
	sphereMat := Material{BaseColor: V3(0.95, 0.78, 0.35), Metallic: 1.0, Roughness: 0.22}

	smallVerts, smallIdx := makeSphere(16, 12)
	smallModel := Translation(0.15, 0.34, 1.15).Mul(Scaling(0.34, 0.34, 0.34))
	smallMat := Material{BaseColor: V3(0.16, 0.42, 0.78), Metallic: 0.0, Roughness: 0.12}

	items := []sceneItem{
		{groundVerts, groundIdx, Identity(), groundMat},
		{cubeVerts, cubeIdx, boxModel, boxMat},
		{sphereVerts, sphereIdx, sphereModel, sphereMat},
		{smallVerts, smallIdx, smallModel, smallMat},
	}

	sun := DirectionalLight{Direction: V3(0.5, 0.9, 0.6).Normalize(), Color: V3(1.0, 0.96, 0.9), Intensity: 3.0}
	fill := DirectionalLight{Direction: V3(-0.6, 0.45, -0.5).Normalize(), Color: V3(0.6, 0.7, 0.9), Intensity: 0.9}
	ambient := V3(0.08, 0.09, 0.11)

	shadow := NewShadowMap(sun.Direction, V3(0, 0.5, 0), 5.0, 128, 0.001)
	for _, it := range items {
		shadow.RenderDepth(it.verts, it.indices, it.model)
	}

	r := NewRenderer(cam, fb)
	r.Lights = []DirectionalLight{sun, fill}
	r.Ambient = ambient
	r.Shadow = shadow
	r.CullBackface = true
	r.Exposure = 1.0
	return r, items
}

// RenderCanonicalPBR renders the fixed reference PBR scene (shadow-mapped
// ground, rotated dielectric box, metallic sphere, small dielectric sphere) as
// binary PPM bytes.
func RenderCanonicalPBR(width, height int) []byte {
	r, items := buildCanonicalPBR(width, height)
	for _, it := range items {
		r.Draw(it.verts, it.indices, it.model, it.mat)
	}
	return r.FB.EncodePPM(1.0)
}
''',
    "pbr.go": r'''package raster3d

import "math"

// Material describes a Cook-Torrance GGX metallic-roughness surface.
type Material struct {
	BaseColor Vec3
	Metallic  float64 // 0 = dielectric, 1 = metal
	Roughness float64 // 0..1 perceptual roughness
	Emissive  Vec3
}

// DirectionalLight is an infinitely distant light. Direction is the unit vector
// pointing TOWARD the light from any surface.
type DirectionalLight struct {
	Direction Vec3
	Color     Vec3
	Intensity float64
}

func clamp01(x float64) float64 {
	if x < 0 || math.IsNaN(x) {
		return 0
	}
	if x > 1 {
		return 1
	}
	return x
}

// FresnelSchlick evaluates Schlick's Fresnel approximation component-wise.
func FresnelSchlick(cosTheta float64, F0 Vec3) Vec3 {
	c := clamp01(cosTheta)
	m := 1.0 - c
	p := m * m * m * m * m
	return Vec3{
		F0.X + (1.0-F0.X)*p,
		F0.Y + (1.0-F0.Y)*p,
		F0.Z + (1.0-F0.Z)*p,
	}
}

// DistributionGGX returns the Trowbridge-Reitz GGX normal distribution function.
func DistributionGGX(NdotH, roughness float64) float64 {
	if NdotH <= 0 {
		return 0
	}
	if roughness < 0.04 {
		roughness = 0.04
	}
	if roughness > 1 {
		roughness = 1
	}
	a := roughness * roughness
	a2 := a * a
	denom := NdotH*NdotH*(a2-1.0) + 1.0
	return a2 / (math.Pi * denom * denom)
}

// GeometrySchlickGGX returns one term of the Smith geometry function for
// direct lighting: k = (roughness + 1)^2 / 8, G1 = NdotX / (NdotX*(1-k) + k).
func GeometrySchlickGGX(NdotX, roughness float64) float64 {
	if NdotX <= 0 {
		return 0
	}
	if roughness < 0.04 {
		roughness = 0.04
	}
	if roughness > 1 {
		roughness = 1
	}
	k := (roughness + 1.0) * (roughness + 1.0) / 8.0
	return NdotX / (NdotX*(1.0-k) + k)
}

// GeometrySmith combines the two direct-light geometry terms.
func GeometrySmith(NdotV, NdotL, roughness float64) float64 {
	return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness)
}

// EvaluateBRDF returns the Cook-Torrance BRDF value (without the NdotL factor):
//
//	F0 = mix(0.04, BaseColor, Metallic)
//	H  = normalize(V + L)
//	F  = FresnelSchlick(max(dot(V,H),0), F0)
//	D  = DistributionGGX(max(dot(N,H),0), Roughness)
//	G  = GeometrySmith(dot(N,V), dot(N,L), Roughness)
//	diffuse  = (1 - F) * (1 - Metallic) * BaseColor / pi
//	specular = D * G * F / (4 * dot(N,V) * dot(N,L))
//
// The result is 0 when dot(N,V) <= 0 or dot(N,L) <= 0. Roughness is clamped to
// [0.04, 1] and Metallic to [0, 1].
func EvaluateBRDF(N, V, L Vec3, mat Material) Vec3 {
	N = N.Normalize()
	V = V.Normalize()
	L = L.Normalize()
	NdotV := N.Dot(V)
	NdotL := N.Dot(L)
	if NdotV <= 1e-9 || NdotL <= 1e-9 {
		return Vec3{}
	}
	metal := clamp01(mat.Metallic)
	F0 := Vec3{
		0.04*(1.0-metal) + mat.BaseColor.X*metal,
		0.04*(1.0-metal) + mat.BaseColor.Y*metal,
		0.04*(1.0-metal) + mat.BaseColor.Z*metal,
	}
	H := V.Add(L).Normalize()
	NdotH := math.Max(0, N.Dot(H))
	VdotH := math.Max(0, V.Dot(H))
	F := FresnelSchlick(VdotH, F0)
	D := DistributionGGX(NdotH, mat.Roughness)
	G := GeometrySmith(NdotV, NdotL, mat.Roughness)
	inv := 1.0 / (4.0 * NdotV * NdotL)
	spec := Vec3{
		D * G * F.X * inv,
		D * G * F.Y * inv,
		D * G * F.Z * inv,
	}
	kD := Vec3{
		(1.0 - F.X) * (1.0 - metal),
		(1.0 - F.Y) * (1.0 - metal),
		(1.0 - F.Z) * (1.0 - metal),
	}
	diffuse := Vec3{
		kD.X * mat.BaseColor.X / math.Pi,
		kD.Y * mat.BaseColor.Y / math.Pi,
		kD.Z * mat.BaseColor.Z / math.Pi,
	}
	return diffuse.Add(spec)
}

// DirectLight returns the outgoing radiance contribution of one directional light:
// EvaluateBRDF(N,V,L,mat) * max(dot(N,L),0) * light.Color * light.Intensity * shadow.
func DirectLight(N, V, L Vec3, mat Material, light DirectionalLight, shadow float64) Vec3 {
	N = N.Normalize()
	L = L.Normalize()
	nDotL := N.Dot(L)
	if nDotL <= 0 {
		return Vec3{}
	}
	if shadow < 0 {
		shadow = 0
	}
	if shadow > 1 {
		shadow = 1
	}
	brdf := EvaluateBRDF(N, V, L, mat)
	scale := nDotL * light.Intensity * shadow
	return brdf.MulV(light.Color).Mul(scale)
}

// ToneMapACES applies the Narkowicz ACES filmic tone map fit, per channel:
//
//	x' = clamp((x*(2.51*x + 0.03)) / (x*(2.43*x + 0.59) + 0.14), 0, 1)
//
// Negative and NaN inputs map to 0.
func ToneMapACES(c Vec3) Vec3 {
	f := func(x float64) float64 {
		if x <= 0 || math.IsNaN(x) {
			return 0
		}
		v := (x * (2.51*x + 0.03)) / (x*(2.43*x+0.59) + 0.14)
		return clamp01(v)
	}
	return Vec3{f(c.X), f(c.Y), f(c.Z)}
}

// LinearToSRGB applies the exact sRGB transfer curve to clamped linear [0,1] values.
func LinearToSRGB(c Vec3) Vec3 {
	f := func(x float64) float64 {
		x = clamp01(x)
		if x <= 0.0031308 {
			return 12.92 * x
		}
		return 1.055*math.Pow(x, 1.0/2.4) - 0.055
	}
	return Vec3{f(c.X), f(c.Y), f(c.Z)}
}
''',
    "shadow.go": r'''package raster3d

import "math"

// ShadowMap stores an orthographic depth map rendered from a directional light.
type ShadowMap struct {
	Size       int
	Depth      []float64 // row-major (row 0 = top of light view), depth in [0,1], cleared to 1.0
	LightVP    Mat4      // world -> light clip-space view-projection
	LightDir   Vec3      // unit vector pointing toward the light
	Bias       float64   // depth bias subtracted from the sample depth (light-space [0,1] units)
	NormalBias float64   // world-space offset along the surface normal before projecting
}

// NewShadowMap builds an orthographic shadow map looking along -lightDir at
// center, covering a cube of half-extent radius. Bias is a depth bias in [0,1]
// light-space depth units; NormalBias is set to 1.5 texels in world units
// (1.5 * 2*radius / size).
func NewShadowMap(lightDir Vec3, center Vec3, radius float64, size int, bias float64) *ShadowMap {
	dir := lightDir.Normalize()
	if size < 1 {
		size = 1
	}
	if radius <= 0 {
		radius = 1
	}
	dist := 4.0 * radius
	eye := center.Add(dir.Mul(dist))
	up := V3(0, 1, 0)
	if math.Abs(dir.Y) > 0.99 {
		up = V3(0, 0, 1)
	}
	view := LookAt(eye, center, up)
	proj := Ortho(-radius, radius, -radius, radius, 0.1, dist+2.0*radius)
	depth := make([]float64, size*size)
	for i := range depth {
		depth[i] = 1.0
	}
	return &ShadowMap{
		Size:       size,
		Depth:      depth,
		LightVP:    proj.Mul(view),
		LightDir:   dir,
		Bias:       bias,
		NormalBias: 1.5 * (2.0 * radius / float64(size)),
	}
}

type screenVert struct {
	sx, sy float64
	depth  float64
}

// RenderDepth rasterizes the depth of the given mesh (model space -> world via
// model) into the shadow map. Both triangle windings are rasterized.
func (sm *ShadowMap) RenderDepth(verts []Vertex, indices []int, model Mat4) {
	if sm == nil || len(verts) == 0 {
		return
	}
	if indices == nil {
		indices = make([]int, len(verts))
		for i := range indices {
			indices[i] = i
		}
	}
	size := sm.Size
	for t := 0; t+2 < len(indices); t += 3 {
		var poly []clipVertex
		for k := 0; k < 3; k++ {
			v := verts[indices[t+k]]
			wp := model.TransformPoint(v.Pos)
			poly = append(poly, clipVertex{
				clip:  sm.LightVP.MulVec4(V4(wp.X, wp.Y, wp.Z, 1)),
				world: wp,
			})
		}
		clipped := clipFrustumVerts(poly)
		if len(clipped) < 3 {
			continue
		}
		proj := make([]screenVert, len(clipped))
		for i, cv := range clipped {
			w := cv.clip.W
			if w <= 1e-12 {
				w = 1e-12
			}
			invW := 1.0 / w
			ndcX := cv.clip.X * invW
			ndcY := cv.clip.Y * invW
			ndcZ := cv.clip.Z * invW
			proj[i] = screenVert{
				sx:    (ndcX*0.5 + 0.5) * float64(size),
				sy:    (1.0 - (ndcY*0.5 + 0.5)) * float64(size),
				depth: ndcZ*0.5 + 0.5,
			}
		}
		for i := 1; i+1 < len(proj); i++ {
			sm.rasterDepthTriangle(proj[0], proj[i], proj[i+1])
		}
	}
}

func (sm *ShadowMap) rasterDepthTriangle(a, b, c screenVert) {
	area2 := edge2D(a.sx, a.sy, b.sx, b.sy, c.sx, c.sy)
	if area2 == 0 {
		return
	}
	size := sm.Size
	minX := int(math.Floor(math.Min(a.sx, math.Min(b.sx, c.sx))))
	maxX := int(math.Ceil(math.Max(a.sx, math.Max(b.sx, c.sx))))
	minY := int(math.Floor(math.Min(a.sy, math.Min(b.sy, c.sy))))
	maxY := int(math.Ceil(math.Max(a.sy, math.Max(b.sy, c.sy))))
	if minX < 0 {
		minX = 0
	}
	if minY < 0 {
		minY = 0
	}
	if maxX > size-1 {
		maxX = size - 1
	}
	if maxY > size-1 {
		maxY = size - 1
	}
	for y := minY; y <= maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x <= maxX; x++ {
			px := float64(x) + 0.5
			e0 := edge2D(b.sx, b.sy, c.sx, c.sy, px, py)
			e1 := edge2D(c.sx, c.sy, a.sx, a.sy, px, py)
			e2 := edge2D(a.sx, a.sy, b.sx, b.sy, px, py)
			if !insideEdge(e0, area2, b.sx, b.sy, c.sx, c.sy) ||
				!insideEdge(e1, area2, c.sx, c.sy, a.sx, a.sy) ||
				!insideEdge(e2, area2, a.sx, a.sy, b.sx, b.sy) {
				continue
			}
			wA, wB, wC := e0/area2, e1/area2, e2/area2
			depth := wA*a.depth + wB*b.depth + wC*c.depth
			if depth < 0 || depth > 1 {
				continue
			}
			idx := y*size + x
			if depth < sm.Depth[idx] {
				sm.Depth[idx] = depth
			}
		}
	}
}

// Sample returns a percentage-closer-filtered shadow visibility in [0,1]
// (1 = fully lit, 0 = fully shadowed) for world point p with surface normal n:
//
//   - offset p by normalize(n) * NormalBias;
//   - transform by LightVP, divide by clip w, reject points outside NDC [-1,1]^3;
//   - depth = ndc.z*0.5 + 0.5 - Bias;
//   - texel coordinates (tx, ty) = (floor(u*size), floor(v*size)) with
//     u = ndc.x*0.5+0.5 and v = 1-(ndc.y*0.5+0.5);
//   - average 9 taps (tx+dx, ty+dy), dx,dy in {-1,0,1}, clamped to [0,size-1];
//     a tap is lit when depth <= Depth[ty*size+tx].
func (sm *ShadowMap) Sample(p Vec3, n Vec3) float64 {
	if sm == nil || len(sm.Depth) == 0 {
		return 1.0
	}
	q := p
	if sm.NormalBias != 0 {
		nn := n.Normalize()
		if nn.LengthSq() > 0 {
			q = p.Add(nn.Mul(sm.NormalBias))
		}
	}
	clip := sm.LightVP.MulVec4(V4(q.X, q.Y, q.Z, 1))
	if clip.W <= 1e-12 {
		return 1.0
	}
	ndc := clip.XYZ().Div(clip.W)
	if ndc.X < -1 || ndc.X > 1 || ndc.Y < -1 || ndc.Y > 1 || ndc.Z < -1 || ndc.Z > 1 {
		return 1.0
	}
	depth := ndc.Z*0.5 + 0.5 - sm.Bias
	u := ndc.X*0.5 + 0.5
	v := 1.0 - (ndc.Y*0.5 + 0.5)
	baseX := int(math.Floor(u * float64(sm.Size)))
	baseY := int(math.Floor(v * float64(sm.Size)))
	lit := 0.0
	for dy := -1; dy <= 1; dy++ {
		for dx := -1; dx <= 1; dx++ {
			ix := clampInt(baseX+dx, 0, sm.Size-1)
			iy := clampInt(baseY+dy, 0, sm.Size-1)
			if depth <= sm.Depth[iy*sm.Size+ix] {
				lit++
			}
		}
	}
	return lit / 9.0
}
''',
}

_T2_HIDDEN = r'''package raster3d

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"io"
	"math"
	"strconv"
	"strings"
	"testing"
)

func v3near(a, b Vec3, tol float64) bool {
	return math.Abs(a.X-b.X) <= tol && math.Abs(a.Y-b.Y) <= tol && math.Abs(a.Z-b.Z) <= tol
}

func v4near(a, b Vec4, tol float64) bool {
	return math.Abs(a.X-b.X) <= tol && math.Abs(a.Y-b.Y) <= tol && math.Abs(a.Z-b.Z) <= tol && math.Abs(a.W-b.W) <= tol
}

func mat4Near(a, b Mat4, tol float64) bool {
	for r := 0; r < 4; r++ {
		for c := 0; c < 4; c++ {
			if math.Abs(a[r][c]-b[r][c]) > tol {
				return false
			}
		}
	}
	return true
}

func TestHidden_camera_matrices(t *testing.T) {
	// LookAt known case: eye (0,0,5), target origin, up +Y is a pure -Z translation.
	view2 := LookAt(V3(0, 0, 5), V3(0, 0, 0), V3(0, 1, 0))
	if !mat4Near(view2, Translation(0, 0, -5), 1e-12) {
		t.Fatalf("LookAt(0,0,5 -> origin) = %v, want translation(0,0,-5)", view2)
	}

	eye := V3(0, 2, 5)
	target := V3(0, 0, 0)
	up := V3(0, 1, 0)
	view := LookAt(eye, target, up)
	dist := target.Sub(eye).Length()
	if !v3near(view.TransformPoint(eye), V3(0, 0, 0), 1e-9) {
		t.Fatalf("view(eye) = %v, want origin", view.TransformPoint(eye))
	}
	if !v3near(view.TransformPoint(target), V3(0, 0, -dist), 1e-9) {
		t.Fatalf("view(target) = %v, want (0,0,%.6f)", view.TransformPoint(target), -dist)
	}
	fwd := target.Sub(eye).Normalize()
	right := fwd.Cross(up).Normalize()
	trueUp := right.Cross(fwd)
	if !v3near(view.TransformPoint(eye.Add(right.Mul(2))), V3(2, 0, 0), 1e-9) {
		t.Fatalf("camera right axis is wrong: got %v", view.TransformPoint(eye.Add(right.Mul(2))))
	}
	if !v3near(view.TransformPoint(eye.Add(trueUp.Mul(3))), V3(0, 3, 0), 1e-9) {
		t.Fatalf("camera up axis is wrong: got %v", view.TransformPoint(eye.Add(trueUp.Mul(3))))
	}

	// Perspective: near maps to NDC z=-1, far to +1, and FOV/aspect are right.
	fov, aspect, near, far := 60.0, 1.5, 0.5, 50.0
	proj := Perspective(fov, aspect, near, far)
	projClip := func(p Vec3) Vec4 { return proj.MulVec4(V4(p.X, p.Y, p.Z, 1)) }
	checkNdc := func(p Vec3, want Vec3) {
		t.Helper()
		c := projClip(p)
		if c.W <= 0 {
			t.Fatalf("projection of %v has w=%v <= 0", p, c.W)
		}
		ndc := V3(c.X/c.W, c.Y/c.W, c.Z/c.W)
		if !v3near(ndc, want, 1e-9) {
			t.Fatalf("Perspective ndc(%v) = %v, want %v", p, ndc, want)
		}
	}
	checkNdc(V3(0, 0, -near), V3(0, 0, -1))
	checkNdc(V3(0, 0, -far), V3(0, 0, 1))
	tanHalf := math.Tan(fov * math.Pi / 360.0)
	checkNdc(V3(tanHalf*aspect*near, tanHalf*near, -near), V3(1, 1, -1))
	checkNdc(V3(-tanHalf*aspect*far, -tanHalf*far, -far), V3(-1, -1, 1))

	// Ortho maps the view box to NDC [-1,1]^3.
	ortho := Ortho(-2, 4, -1, 3, 1, 11)
	if !v3near(ortho.TransformPoint(V3(-2, -1, -1)), V3(-1, -1, -1), 1e-9) {
		t.Fatalf("Ortho near-left-bottom = %v", ortho.TransformPoint(V3(-2, -1, -1)))
	}
	if !v3near(ortho.TransformPoint(V3(4, 3, -11)), V3(1, 1, 1), 1e-9) {
		t.Fatalf("Ortho far-right-top = %v", ortho.TransformPoint(V3(4, 3, -11)))
	}

	// Mul / MulVec4 / Inverse / NormalMatrix.
	A := Translation(1, -2, 0.5).Mul(RotationY(0.7)).Mul(RotationX(-0.3))
	B := Scaling(2, 0.5, 1.5).Mul(RotationZ(0.4))
	p := V3(0.3, -0.7, 1.1)
	chained := A.Mul(B).MulVec4(V4(p.X, p.Y, p.Z, 1))
	stepwise := A.MulVec4(B.MulVec4(V4(p.X, p.Y, p.Z, 1)))
	if !v4near(chained, stepwise, 1e-9) {
		t.Fatalf("Mul/MulVec4 mismatch: %v vs %v", chained, stepwise)
	}
	M := A.Mul(B)
	if !mat4Near(M.Mul(M.Inverse()), Identity(), 1e-9) {
		t.Fatalf("M * M.Inverse != Identity: %v", M.Mul(M.Inverse()))
	}
	if back := M.Inverse().TransformPoint(M.TransformPoint(p)); !v3near(back, p, 1e-9) {
		t.Fatalf("inverse round trip: %v want %v", back, p)
	}
	nm := RotationY(0.7).Mul(Scaling(2, 0.5, 1.5)).NormalMatrix()
	ln := V3(1, 2, -1).Normalize()
	gotN := nm.MulVec(ln).Normalize()
	wantN := RotationY(0.7).TransformDir(V3(ln.X/2, ln.Y/0.5, ln.Z/1.5)).Normalize()
	if !v3near(gotN, wantN, 1e-9) {
		t.Fatalf("NormalMatrix got %v want %v", gotN, wantN)
	}

	// Camera wrapper: ViewProjection order must be Projection * View.
	cam := NewCamera(eye, target, up, 60, aspect, near, far)
	if !mat4Near(cam.ViewMatrix(), view, 1e-12) {
		t.Fatalf("Camera.ViewMatrix mismatch")
	}
	if !mat4Near(cam.ViewProjection(), cam.ProjectionMatrix().Mul(cam.ViewMatrix()), 1e-12) {
		t.Fatalf("Camera.ViewProjection must be Projection * View")
	}
	clip := cam.ClipPoint(V3(1, 2, -1))
	manual := cam.ProjectionMatrix().Mul(cam.ViewMatrix()).MulVec4(V4(1, 2, -1, 1))
	if !v4near(clip, manual, 1e-9) {
		t.Fatalf("ClipPoint mismatch: %v vs %v", clip, manual)
	}
}

func TestHidden_clip_near_plane(t *testing.T) {
	// Direct homogeneous Sutherland-Hodgman near-plane clipping: z + w >= 0.
	poly := []Vec4{
		V4(-1, 0, -0.5, 1), // inside (f = 0.5)
		V4(-1, 0, -2, 1),   // outside (f = -1)
		V4(1, 0, 0, 1),     // inside (f = 1)
		V4(1, 0, -2, 1),    // outside (f = -1)
	}
	clipped := ClipPolygonNear(poly)
	want := []Vec4{
		V4(-1.0/3.0, 0, -1, 1), // intersection D->A
		V4(-1, 0, -0.5, 1),     // A
		V4(-1, 0, -1, 1),       // intersection A->B
		V4(0, 0, -1, 1),        // intersection B->C
		V4(1, 0, 0, 1),         // C
		V4(1, 0, -1, 1),        // intersection C->D
	}
	if len(clipped) != len(want) {
		t.Fatalf("ClipPolygonNear vertex count = %d, want %d (%v)", len(clipped), len(want), clipped)
	}
	// Accept any cyclic rotation of the expected Sutherland-Hodgman output.
	start := -1
	for i := range clipped {
		if v4near(clipped[i], want[0], 1e-9) {
			start = i
			break
		}
	}
	if start < 0 {
		t.Fatalf("clipped polygon %v does not contain expected first vertex %v", clipped, want[0])
	}
	for k := range want {
		got := clipped[(start+k)%len(clipped)]
		if !v4near(got, want[k], 1e-9) {
			t.Fatalf("clipped vertex %d = %v, want %v", k, got, want[k])
		}
		if got.Z+got.W < -1e-9 {
			t.Fatalf("clipped vertex %d violates z+w >= 0: %v", k, got)
		}
	}

	// Fully inside polygon is unchanged; fully outside is empty.
	inside := []Vec4{V4(-0.5, -0.5, 0, 1), V4(0.5, -0.5, 0, 1), V4(0, 0.5, 0, 1)}
	if got := ClipPolygonNear(inside); len(got) != 3 {
		t.Fatalf("fully-inside polygon clipped to %d vertices, want 3", len(got))
	}
	outside := []Vec4{V4(-0.5, 0, -2, 1), V4(0.5, 0, -2, 1), V4(0, 1, -2, 1)}
	if got := ClipPolygonNear(outside); len(got) != 0 {
		t.Fatalf("fully-outside polygon clipped to %d vertices, want 0", len(got))
	}

	// Frustum clip on a polygon exceeding x=w and y=-w.
	// All output vertices must satisfy -w <= x,y,z <= w.
	big := []Vec4{V4(3, 0, 0, 1), V4(0, -3, 0, 1), V4(-1, 0, 0, 1), V4(0, 1, 0, 1)}
	fc := ClipPolygonFrustum(big)
	if len(fc) < 3 {
		t.Fatalf("ClipPolygonFrustum returned %d vertices", len(fc))
	}
	for i, v := range fc {
		if v.W <= 0 || math.Abs(v.X) > v.W+1e-9 || math.Abs(v.Y) > v.W+1e-9 || math.Abs(v.Z) > v.W+1e-9 {
			t.Fatalf("frustum-clipped vertex %d outside clip volume: %v", i, v)
		}
	}
	if got := ClipPolygonFrustum([]Vec4{V4(2, 0, 0, 1), V4(3, 1, 0, 1), V4(2, 2, 0, 1)}); len(got) != 0 {
		t.Fatalf("polygon entirely right of frustum should clip to empty, got %v", got)
	}

	// End-to-end: a world-space triangle straddling the camera near plane.
	cam := NewCamera(V3(0, 0, 0), V3(0, 0, -1), V3(0, 1, 0), 90, 1, 0.5, 10)
	const W, H = 64, 64
	fb := NewFramebuffer(W, H)
	fb.Clear(V3(0, 0, 0))
	r := NewRenderer(cam, fb)
	mat := Material{Emissive: V3(1, 1, 1)}
	world := []Vertex{
		{Pos: V3(-0.6, -0.6, -2)},
		{Pos: V3(0.6, -0.6, -2)},
		{Pos: V3(0, 0.6, 1)}, // behind the camera
	}
	r.Draw(world, []int{0, 1, 2}, Identity(), mat)

	// Analytic clip-space polygon for this camera (view is identity, tanHalf ~ 1).
	clipA := cam.ClipPoint(world[0].Pos)
	clipB := cam.ClipPoint(world[1].Pos)
	clipC := cam.ClipPoint(world[2].Pos)
	clippedPoly := ClipPolygonFrustum([]Vec4{clipA, clipB, clipC})
	if len(clippedPoly) != 4 {
		t.Fatalf("near-plane straddling triangle should have 4 clipped vertices, got %d", len(clippedPoly))
	}
	for i, v := range clippedPoly {
		if v.W <= 0 {
			t.Fatalf("clipped vertex %d has w=%v <= 0", i, v.W)
		}
		if v.Z+v.W < -1e-9 {
			t.Fatalf("clipped vertex %d violates near plane: %v", i, v)
		}
	}

	// Screen-space polygon (for expected area).
	type pt struct{ x, y float64 }
	scr := make([]pt, len(clippedPoly))
	for i, v := range clippedPoly {
		ndc := V3(v.X/v.W, v.Y/v.W, v.Z/v.W)
		scr[i] = pt{(ndc.X*0.5 + 0.5) * W, (1 - (ndc.Y*0.5 + 0.5)) * H}
	}
	area := 0.0
	for i := range scr {
		j := (i + 1) % len(scr)
		area += scr[i].x*scr[j].y - scr[j].x*scr[i].y
	}
	area = math.Abs(area) / 2

	covered := 0
	for y := 0; y < H; y++ {
		for x := 0; x < W; x++ {
			idx := y*W + x
			c := fb.Color[idx]
			if math.IsNaN(c.X) || math.IsNaN(c.Y) || math.IsNaN(c.Z) || math.IsInf(c.X, 0) {
				t.Fatalf("NaN/Inf pixel written by near-plane clipped triangle at (%d,%d): %v", x, y, c)
			}
			if math.IsNaN(fb.Depth[idx]) {
				t.Fatalf("NaN depth at (%d,%d)", x, y)
			}
			if fb.Coverage[idx] > 0 {
				covered++
			}
		}
	}
	if covered == 0 {
		t.Fatalf("near-plane clipped triangle drew no pixels")
	}
	if math.Abs(float64(covered)-area) > 0.2*area+20 {
		t.Fatalf("covered pixel count %d inconsistent with expected clipped area %.1f", covered, area)
	}
	// Lower-center pixel is inside the clipped triangle; top-center pixel is outside
	// (it would only be covered if the behind-camera vertex were projected naively).
	if fb.Coverage[37*W+W/2] == 0 {
		t.Fatalf("expected lower-center pixel (32,37) covered by clipped triangle")
	}
	if fb.Coverage[8*W+W/2] != 0 {
		t.Fatalf("top-center pixel covered; behind-camera vertex was not clipped")
	}
}

func TestHidden_perspective_uv(t *testing.T) {
	// Steep depth quad: near edge at z=-1, far edge at z=-4, FOV 90, 64x64.
	cam := NewCamera(V3(0, 0, 0), V3(0, 0, -1), V3(0, 1, 0), 90, 1, 0.1, 100)
	const W, H = 64, 64
	fb := NewFramebuffer(W, H)
	fb.Clear(V3(0, 0, 0))
	r := NewRenderer(cam, fb)
	mat := Material{Emissive: V3(1, 1, 1)}
	verts := []Vertex{
		{Pos: V3(-0.9, -0.9, -1), Normal: V3(0, 0, 1), UV: V2(0, 0)},
		{Pos: V3(0.9, -0.9, -1), Normal: V3(0, 0, 1), UV: V2(1, 0)},
		{Pos: V3(0.9, 0.9, -4), Normal: V3(0, 0, 1), UV: V2(1, 1)},
		{Pos: V3(-0.9, 0.9, -4), Normal: V3(0, 0, 1), UV: V2(0, 1)},
	}
	r.Draw(verts, []int{0, 1, 2, 0, 2, 3}, Identity(), mat)

	// Independent projection of the 4 vertices (FOV 90 aspect 1 => ndc = (x,-y)/w, tanHalf=1).
	type sv struct {
		x, y, w float64
		uv      Vec2
	}
	tanHalf := math.Tan(90 * math.Pi / 360.0)
	proj := make([]sv, 4)
	for i, v := range verts {
		w := -v.Pos.Z
		ndcX := v.Pos.X / (w * tanHalf)
		ndcY := v.Pos.Y / (w * tanHalf)
		proj[i] = sv{
			x:  (ndcX*0.5 + 0.5) * W,
			y:  (1 - (ndcY*0.5 + 0.5)) * H,
			w:  w,
			uv: v.UV,
		}
	}
	edge := func(a, b sv, px, py float64) float64 {
		return (b.x-a.x)*(py-a.y) - (b.y-a.y)*(px-a.x)
	}
	// Triangle indices: (0,1,2) and (0,2,3).
	triUV := func(tri [3]int, px, py float64) (Vec2, bool) {
		a, b, c := proj[tri[0]], proj[tri[1]], proj[tri[2]]
		area := edge(a, b, c.x, c.y)
		if area == 0 {
			return Vec2{}, false
		}
		e0 := edge(b, c, px, py)
		e1 := edge(c, a, px, py)
		e2 := edge(a, b, px, py)
		test := func(e float64) bool {
			if area < 0 {
				return e <= 1e-9
			}
			return e >= -1e-9
		}
		if !test(e0) || !test(e1) || !test(e2) {
			return Vec2{}, false
		}
		b0, b1, b2 := e0/area, e1/area, e2/area
		iw0, iw1, iw2 := b0/a.w, b1/b.w, b2/c.w
		denom := iw0 + iw1 + iw2
		p0, p1, p2 := iw0/denom, iw1/denom, iw2/denom
		return a.uv.Mul(p0).Add(b.uv.Mul(p1)).Add(c.uv.Mul(p2)), true
	}

	covered := 0
	maxErr := 0.0
	maxAffineDiff := 0.0
	for y := 0; y < H; y++ {
		for x := 0; x < W; x++ {
			idx := y*W + x
			if fb.Coverage[idx] == 0 {
				continue
			}
			covered++
			px, py := float64(x)+0.5, float64(y)+0.5
			got := fb.UV[idx]
			var expected Vec2
			ok := false
			for _, tri := range [][3]int{{0, 1, 2}, {0, 2, 3}} {
				if uv, hit := triUV(tri, px, py); hit {
					expected = uv
					ok = true
					break
				}
			}
			if !ok {
				t.Fatalf("covered pixel (%d,%d) not inside either projected triangle", x, y)
			}
			err := math.Max(math.Abs(got.X-expected.X), math.Abs(got.Y-expected.Y))
			if err > maxErr {
				maxErr = err
			}
			// Compare with affine interpolation to ensure this test is discriminative.
			for _, tri := range [][3]int{{0, 1, 2}, {0, 2, 3}} {
				a, b, c := proj[tri[0]], proj[tri[1]], proj[tri[2]]
				area := edge(a, b, c.x, c.y)
				e0 := edge(b, c, px, py)
				e1 := edge(c, a, px, py)
				e2 := edge(a, b, px, py)
				aff := a.uv.Mul(e0 / area).Add(b.uv.Mul(e1 / area)).Add(c.uv.Mul(e2 / area))
				d := math.Max(math.Abs(aff.X-expected.X), math.Abs(aff.Y-expected.Y))
				if d > maxAffineDiff {
					maxAffineDiff = d
				}
			}
			if math.Abs(fb.Normal[idx].Z-1.0) > 1e-6 {
				t.Fatalf("interpolated normal should be (0,0,1), got %v", fb.Normal[idx])
			}
		}
	}
	if covered < 1000 {
		t.Fatalf("steep quad covered only %d pixels", covered)
	}
	if maxErr > 1e-4 {
		t.Fatalf("perspective-correct UV max error = %.6f (affine interpolation error would be %.4f); 1/w interpolation is missing", maxErr, maxAffineDiff)
	}
	if maxAffineDiff < 0.02 {
		t.Fatalf("test geometry is not steep enough: affine vs perspective UV differs by only %.4f", maxAffineDiff)
	}
}

func TestHidden_raster_coverage_winding(t *testing.T) {
	cam := NewCamera(V3(0, 0, 0), V3(0, 0, -1), V3(0, 1, 0), 90, 1, 0.1, 100)
	const W, H = 64, 64
	t0 := 1.0 / math.Tan(90*math.Pi/360.0)
	// World position that projects exactly to screen (sx, sy) at depth z.
	worldAt := func(sx, sy, z float64) Vec3 {
		ndcX := 2*sx/W - 1
		ndcY := 1 - 2*sy/H
		w := -z
		return V3(ndcX*w/t0, ndcY*w/t0, z)
	}

	quad := []Vertex{
		{Pos: worldAt(0, H, -1), UV: V2(0, 1)}, // bottom-left
		{Pos: worldAt(W, H, -1), UV: V2(1, 1)}, // bottom-right
		{Pos: worldAt(W, 0, -1), UV: V2(1, 0)}, // top-right
		{Pos: worldAt(0, 0, -1), UV: V2(0, 0)}, // top-left
	}
	white := Material{Emissive: V3(1, 1, 1)}
	fb := NewFramebuffer(W, H)
	r := NewRenderer(cam, fb)

	// 1. Full-screen quad split along the exact pixel-center diagonal.
	fb.Clear(V3(0, 0, 0))
	r.CullBackface = false
	r.Draw(quad, []int{0, 1, 2, 0, 2, 3}, Identity(), white)
	cracks := 0
	double := 0
	for i, cov := range fb.Coverage {
		if cov == 0 {
			cracks++
		} else if cov > 1 {
			double++
		}
		_ = i
	}
	if cracks > 0 {
		t.Fatalf("quad coverage has %d uncovered pixels (cracks along shared diagonal); top-left fill rule is wrong", cracks)
	}
	if double > 0 {
		t.Fatalf("quad coverage has %d double-shaded pixels (seams along shared diagonal); top-left fill rule or depth test is wrong", double)
	}
	for y := 0; y < H; y++ {
		for x := 0; x < W; x++ {
			uv := fb.UV[y*W+x]
			if math.IsNaN(uv.X) || math.IsNaN(uv.Y) || uv.X < -1e-9 || uv.X > 1+1e-9 || uv.Y < -1e-9 || uv.Y > 1+1e-9 {
				t.Fatalf("invalid UV %v at (%d,%d) on full-screen quad", uv, x, y)
			}
		}
	}

	// 2. Backface culling: front-facing CCW triangle (0,1,2) draws when enabled;
	// reversed winding (0,2,1) must be culled.
	fb.Clear(V3(0, 0, 0))
	r.CullBackface = true
	r.Draw(quad, []int{0, 1, 2}, Identity(), white)
	frontCov := 0
	for _, c := range fb.Coverage {
		frontCov += c
	}
	if frontCov < 1000 {
		t.Fatalf("front-facing triangle culled incorrectly: coverage=%d", frontCov)
	}
	fb.Clear(V3(0, 0, 0))
	r.Draw(quad, []int{0, 2, 1}, Identity(), white)
	backCov := 0
	for _, c := range fb.Coverage {
		backCov += c
	}
	if backCov != 0 {
		t.Fatalf("back-facing triangle was not culled: coverage=%d", backCov)
	}
	// With culling disabled both windings draw.
	fb.Clear(V3(0, 0, 0))
	r.CullBackface = false
	r.Draw(quad, []int{0, 2, 1}, Identity(), white)
	backCovNoCull := 0
	for _, c := range fb.Coverage {
		backCovNoCull += c
	}
	if backCovNoCull < 1000 {
		t.Fatalf("back-facing triangle should draw with CullBackface=false: coverage=%d", backCovNoCull)
	}

	// 3. Z-buffer: nearer triangle wins regardless of draw order.
	near := []Vertex{
		{Pos: worldAt(16, 48, -1), Normal: V3(0, 0, 1), UV: V2(0, 0)},
		{Pos: worldAt(48, 48, -1), Normal: V3(0, 0, 1), UV: V2(1, 0)},
		{Pos: worldAt(48, 16, -1), Normal: V3(0, 0, 1), UV: V2(1, 1)},
		{Pos: worldAt(16, 16, -1), Normal: V3(0, 0, 1), UV: V2(0, 1)},
	}
	far := []Vertex{
		{Pos: worldAt(0, 64, -3), Normal: V3(0, 0, 1), UV: V2(0, 0)},
		{Pos: worldAt(64, 64, -3), Normal: V3(0, 0, 1), UV: V2(1, 0)},
		{Pos: worldAt(64, 0, -3), Normal: V3(0, 0, 1), UV: V2(1, 1)},
		{Pos: worldAt(0, 0, -3), Normal: V3(0, 0, 1), UV: V2(0, 1)},
	}
	red := Material{Emissive: V3(1, 0, 0)}
	blue := Material{Emissive: V3(0, 0, 1)}
	for _, order := range []string{"far-first", "near-first"} {
		fb.Clear(V3(0, 0, 0))
		r.CullBackface = false
		if order == "far-first" {
			r.Draw(far, []int{0, 1, 2, 0, 2, 3}, Identity(), blue)
			r.Draw(near, []int{0, 1, 2, 0, 2, 3}, Identity(), red)
		} else {
			r.Draw(near, []int{0, 1, 2, 0, 2, 3}, Identity(), red)
			r.Draw(far, []int{0, 1, 2, 0, 2, 3}, Identity(), blue)
		}
		center := fb.At(32, 32)
		if !v3near(center, V3(1, 0, 0), 1e-9) {
			t.Fatalf("%s: center pixel = %v, want red from nearer triangle", order, center)
		}
		corner := fb.At(8, 8)
		if !v3near(corner, V3(0, 0, 1), 1e-9) {
			t.Fatalf("%s: corner pixel = %v, want blue from far triangle", order, corner)
		}
	}
}

func expectedBRDF(N, V, L Vec3, mat Material) Vec3 {
	N = N.Normalize()
	V = V.Normalize()
	L = L.Normalize()
	NdotV := N.Dot(V)
	NdotL := N.Dot(L)
	if NdotV <= 1e-9 || NdotL <= 1e-9 {
		return Vec3{}
	}
	metal := mat.Metallic
	if metal < 0 {
		metal = 0
	}
	if metal > 1 {
		metal = 1
	}
	rough := mat.Roughness
	if rough < 0.04 {
		rough = 0.04
	}
	if rough > 1 {
		rough = 1
	}
	F0 := V3(
		0.04*(1-metal)+mat.BaseColor.X*metal,
		0.04*(1-metal)+mat.BaseColor.Y*metal,
		0.04*(1-metal)+mat.BaseColor.Z*metal,
	)
	H := V.Add(L).Normalize()
	NdotH := math.Max(0, N.Dot(H))
	VdotH := math.Max(0, V.Dot(H))
	m := 1 - VdotH
	p5 := m * m * m * m * m
	F := V3(F0.X+(1-F0.X)*p5, F0.Y+(1-F0.Y)*p5, F0.Z+(1-F0.Z)*p5)
	a := rough * rough
	a2 := a * a
	denom := NdotH*NdotH*(a2-1) + 1
	D := a2 / (math.Pi * denom * denom)
	k := (rough + 1) * (rough + 1) / 8
	g1 := func(x float64) float64 { return x / (x*(1-k) + k) }
	G := g1(NdotV) * g1(NdotL)
	inv := 1 / (4 * NdotV * NdotL)
	spec := V3(D*G*F.X*inv, D*G*F.Y*inv, D*G*F.Z*inv)
	kD := V3((1-F.X)*(1-metal), (1-F.Y)*(1-metal), (1-F.Z)*(1-metal))
	diff := V3(kD.X*mat.BaseColor.X/math.Pi, kD.Y*mat.BaseColor.Y/math.Pi, kD.Z*mat.BaseColor.Z/math.Pi)
	return diff.Add(spec)
}

func TestHidden_brdf_formulas(t *testing.T) {
	// GGX normal distribution.
	if got, want := DistributionGGX(1.0, 0.5), 1.0/(math.Pi*0.0625); math.Abs(got-want) > 1e-9 {
		t.Fatalf("DistributionGGX(1, 0.5) = %.12f want %.12f", got, want)
	}
	{
		a2 := 0.0625
		denom := 0.25*(a2-1) + 1
		want := a2 / (math.Pi * denom * denom)
		if got := DistributionGGX(0.5, 0.5); math.Abs(got-want) > 1e-9 {
			t.Fatalf("DistributionGGX(0.5, 0.5) = %.12f want %.12f", got, want)
		}
	}
	if got := DistributionGGX(0.0, 0.5); got != 0 {
		t.Fatalf("DistributionGGX(0, .5) = %v want 0", got)
	}
	// Smith-Schlick geometry.
	{
		k := (0.5 + 1) * (0.5 + 1) / 8
		want := 0.5 / (0.5*(1-k) + k)
		if got := GeometrySchlickGGX(0.5, 0.5); math.Abs(got-want) > 1e-12 {
			t.Fatalf("GeometrySchlickGGX(0.5,0.5)=%.12f want %.12f", got, want)
		}
		if got := GeometrySchlickGGX(1.0, 0.3); math.Abs(got-1.0) > 1e-12 {
			t.Fatalf("GeometrySchlickGGX(1,0.3)=%v want 1", got)
		}
		gv := GeometrySchlickGGX(0.8, 0.4)
		gl := GeometrySchlickGGX(0.6, 0.4)
		if got := GeometrySmith(0.8, 0.6, 0.4); math.Abs(got-gv*gl) > 1e-12 {
			t.Fatalf("GeometrySmith=%v want %v", got, gv*gl)
		}
	}
	// Fresnel-Schlick.
	{
		f := FresnelSchlick(0.5, V3(0.04, 0.5, 1.0))
		want := V3(0.04+0.96*0.03125, 0.5+0.5*0.03125, 1.0)
		if !v3near(f, want, 1e-12) {
			t.Fatalf("FresnelSchlick=%v want %v", f, want)
		}
	}

	// Full Cook-Torrance BRDF values (catches missing 1/pi, missing (1-metallic)
	// diffuse attenuation, wrong F0 mixing, wrong roughness clamps).
	N := V3(0, 0, 1)
	V := V3(0.3, 0.1, 0.95).Normalize()
	L := V3(-0.4, 0.2, 0.9).Normalize()
	cases := []Material{
		{BaseColor: V3(0.8, 0.4, 0.2), Metallic: 0, Roughness: 0.5},
		{BaseColor: V3(0.9, 0.8, 0.6), Metallic: 1, Roughness: 0.25},
		{BaseColor: V3(0.3, 0.7, 0.9), Metallic: 0.35, Roughness: 0.0},
		{BaseColor: V3(0.9, 0.9, 0.9), Metallic: 0, Roughness: 1.0},
	}
	for i, mat := range cases {
		got := EvaluateBRDF(N, V, L, mat)
		want := expectedBRDF(N, V, L, mat)
		if !v3near(got, want, 1e-9) {
			t.Fatalf("EvaluateBRDF case %d = %v, want %v", i, got, want)
		}
	}
	if got := EvaluateBRDF(N, V, V3(0, 0, -1), cases[0]); got.LengthSq() != 0 {
		t.Fatalf("back-facing light should return zero BRDF, got %v", got)
	}
	// Metallic=1 must have zero diffuse: check a configuration with F near 0 at
	// grazing VdotH where a diffuse term would dominate.
	matM := Material{BaseColor: V3(1, 1, 1), Metallic: 1, Roughness: 0.5}
	got := EvaluateBRDF(N, V, L, matM)
	want := expectedBRDF(N, V, L, matM)
	if !v3near(got, want, 1e-9) {
		t.Fatalf("metallic BRDF = %v want %v", got, want)
	}

	// Direct light = BRDF * NdotL * Color * Intensity * shadow.
	light := DirectionalLight{Direction: L, Color: V3(1.0, 0.8, 0.6), Intensity: 2.5}
	brdf := EvaluateBRDF(N, V, L, cases[0])
	nDotL := N.Dot(L)
	wantDL := brdf.MulV(light.Color).Mul(nDotL * light.Intensity * 0.5)
	gotDL := DirectLight(N, V, L, cases[0], light, 0.5)
	if !v3near(gotDL, wantDL, 1e-9) {
		t.Fatalf("DirectLight with shadow=0.5 = %v want %v", gotDL, wantDL)
	}
	if z := DirectLight(N, V, L, cases[0], light, 0); z.LengthSq() != 0 {
		t.Fatalf("DirectLight with shadow=0 = %v want 0", z)
	}
}

func TestHidden_brdf_reciprocity_energy(t *testing.T) {
	mats := []Material{
		{BaseColor: V3(0.9, 0.6, 0.3), Metallic: 0, Roughness: 0.5},
		{BaseColor: V3(0.9, 0.8, 0.5), Metallic: 1, Roughness: 0.25},
		{BaseColor: V3(0.2, 0.4, 0.8), Metallic: 0.4, Roughness: 0.8},
	}
	N := V3(0, 0, 1)
	dirs := []Vec3{
		V3(0, 0, 1),
		V3(0.3, 0, math.Sqrt(1-0.09)),
		V3(-0.5, 0.2, math.Sqrt(1-0.25-0.04)),
		V3(0.1, -0.7, math.Sqrt(1-0.01-0.49)),
		V3(-0.2, -0.3, math.Sqrt(1-0.04-0.09)),
	}
	for mi, mat := range mats {
		for i, V := range dirs {
			L := dirs[(i+2)%len(dirs)]
			if N.Dot(L) <= 0 {
				continue
			}
			a := EvaluateBRDF(N, V, L, mat)
			b := EvaluateBRDF(N, L, V, mat)
			if !v3near(a, b, 1e-10) {
				t.Fatalf("BRDF reciprocity violated for material %d pair %d: %v vs %v", mi, i, a, b)
			}
		}
	}

	// Cosine-weighted hemispherical integration of BRDF * NdotL (white materials).
	type mc struct {
		name string
		mat  Material
		lo   float64
		hi   float64
	}
	cases := []mc{
		{"dielectric-white-r0.5", Material{BaseColor: V3(1, 1, 1), Metallic: 0, Roughness: 0.5}, 0.85, 1.06},
		{"dielectric-white-r1.0", Material{BaseColor: V3(1, 1, 1), Metallic: 0, Roughness: 1.0}, 0.85, 1.06},
		{"metal-white-r0.5", Material{BaseColor: V3(1, 1, 1), Metallic: 1, Roughness: 0.5}, 0.55, 1.06},
		{"metal-white-r1.0", Material{BaseColor: V3(1, 1, 1), Metallic: 1, Roughness: 1.0}, 0.25, 1.06},
	}
	const Nu, Nv = 20, 40
	for _, c := range cases {
		var energy Vec3
		for i := 0; i < Nu; i++ {
			r := math.Sqrt((float64(i) + 0.5) / float64(Nu))
			for j := 0; j < Nv; j++ {
				phi := 2 * math.Pi * (float64(j) + 0.5) / float64(Nv)
				L := V3(r*math.Cos(phi), r*math.Sin(phi), math.Sqrt(math.Max(0, 1-r*r)))
				brdf := EvaluateBRDF(N, V3(0, 0, 1), L, c.mat)
				for ch, val := range []float64{brdf.X, brdf.Y, brdf.Z} {
					if math.IsNaN(val) || math.IsInf(val, 0) || val < 0 {
						t.Fatalf("%s: invalid BRDF sample %v at dir %v", c.name, brdf, L)
					}
					_ = ch
				}
				// r = sqrt(u) cosine-weighted disk sampling: integral of
				// BRDF*cos(theta) domega = sum BRDF * (pi/(Nu*Nv)).
				w := math.Pi / float64(Nu*Nv)
				energy = energy.Add(brdf.Mul(w))
			}
		}
		for _, e := range []float64{energy.X, energy.Y, energy.Z} {
			if e < c.lo || e > c.hi {
				t.Fatalf("%s: hemispherical reflected energy = %.4f outside [%.2f, %.2f] (missing 1/pi or metallic attenuation?)", c.name, e, c.lo, c.hi)
			}
		}
	}
}

func TestHidden_tone_mapping(t *testing.T) {
	aces := func(x float64) float64 {
		if x <= 0 {
			return 0
		}
		v := (x * (2.51*x + 0.03)) / (x*(2.43*x+0.59) + 0.14)
		if v < 0 {
			return 0
		}
		if v > 1 {
			return 1
		}
		return v
	}
	for _, x := range []float64{0, 0.01, 0.18, 0.5, 1, 2, 8, 100} {
		want := aces(x)
		got := ToneMapACES(V3(x, x, x)).X
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("ToneMapACES(%.3f) = %.9f, want %.9f", x, got, want)
		}
	}
	if ToneMapACES(V3(-1, -0.1, -5)) != (Vec3{}) {
		t.Fatalf("ToneMapACES must clamp negative input to 0")
	}
	srgb := func(x float64) float64 {
		if x <= 0 {
			return 0
		}
		if x >= 1 {
			return 1
		}
		if x <= 0.0031308 {
			return 12.92 * x
		}
		return 1.055*math.Pow(x, 1.0/2.4) - 0.055
	}
	for _, x := range []float64{0, 0.001, 0.002, 0.05, 0.5, 0.9, 1} {
		want := srgb(x)
		got := LinearToSRGB(V3(x, x, x)).X
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("LinearToSRGB(%.4f) = %.9f, want %.9f", x, got, want)
		}
	}
	if math.Abs(LinearToSRGB(V3(-1, 2, 0.5)).X) > 1e-12 || math.Abs(LinearToSRGB(V3(2, 0, 0)).X-1) > 1e-12 {
		t.Fatalf("LinearToSRGB must clamp to [0,1]")
	}

	// Framebuffer.EncodePPM applies exposure, ACES, sRGB and rounding.
	fb := NewFramebuffer(3, 1)
	fb.Color[0] = V3(0, 0, 0)
	fb.Color[1] = V3(1, 1, 1)
	fb.Color[2] = V3(0.5, 0.25, 0.1)
	ppm := fb.EncodePPM(2.0) // exposure 2: pixel1 -> linear 2, pixel2 -> (1, 0.5, 0.2)
	w, h, pix := parsePPMT2(t, ppm)
	if w != 3 || h != 1 || len(pix) != 9 {
		t.Fatalf("EncodePPM produced %dx%d with %d bytes", w, h, len(pix))
	}
	wantPixels := []struct{ r, g, b float64 }{
		{0, 0, 0},
		{srgb(aces(2.0)), srgb(aces(2.0)), srgb(aces(2.0))},
		{srgb(aces(1.0)), srgb(aces(0.5)), srgb(aces(0.2))},
	}
	for i, wp := range wantPixels {
		exp := [3]byte{byte(wp.r*255 + 0.5), byte(wp.g*255 + 0.5), byte(wp.b*255 + 0.5)}
		got := [3]byte{pix[i*3], pix[i*3+1], pix[i*3+2]}
		for c := 0; c < 3; c++ {
			if got[c] != exp[c] {
				t.Fatalf("EncodePPM pixel %d channel %d = %d, want %d", i, c, got[c], exp[c])
			}
		}
	}
}

func parsePPMT2(t *testing.T, data []byte) (int, int, []byte) {
	t.Helper()
	if len(data) < 10 || !bytes.HasPrefix(data, []byte("P6")) {
		t.Fatalf("not a binary PPM (P6): %q", string(data[:min(24, len(data))]))
	}
	pos := 2
	readToken := func() string {
		for pos < len(data) {
			c := data[pos]
			if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
				pos++
				continue
			}
			if c == '#' {
				for pos < len(data) && data[pos] != '\n' {
					pos++
				}
				continue
			}
			break
		}
		start := pos
		for pos < len(data) && data[pos] != ' ' && data[pos] != '\t' && data[pos] != '\r' && data[pos] != '\n' {
			pos++
		}
		return string(data[start:pos])
	}
	wTok, hTok, mTok := readToken(), readToken(), readToken()
	w, e1 := strconv.Atoi(wTok)
	h, e2 := strconv.Atoi(hTok)
	mv, e3 := strconv.Atoi(mTok)
	if e1 != nil || e2 != nil || e3 != nil || w <= 0 || h <= 0 || mv != 255 {
		t.Fatalf("bad PPM header %q %q %q", wTok, hTok, mTok)
	}
	if pos < len(data) && (data[pos] == ' ' || data[pos] == '\t' || data[pos] == '\r' || data[pos] == '\n') {
		pos++
	}
	pix := data[pos:]
	if len(pix) != w*h*3 {
		t.Fatalf("PPM payload %d bytes, want %d", len(pix), w*h*3)
	}
	return w, h, pix
}

func shadowTestScene() ([]Vertex, []int) {
	// Ground quad y=0 x,z in [-6,6], plus an occluder quad y=2 over x,z in [-1,1].
	verts := []Vertex{
		{Pos: V3(-6, 0, -6), Normal: V3(0, 1, 0)},
		{Pos: V3(-6, 0, 6), Normal: V3(0, 1, 0)},
		{Pos: V3(6, 0, 6), Normal: V3(0, 1, 0)},
		{Pos: V3(6, 0, -6), Normal: V3(0, 1, 0)},
		{Pos: V3(-1, 2, -1), Normal: V3(0, 1, 0)},
		{Pos: V3(-1, 2, 1), Normal: V3(0, 1, 0)},
		{Pos: V3(1, 2, 1), Normal: V3(0, 1, 0)},
		{Pos: V3(1, 2, -1), Normal: V3(0, 1, 0)},
	}
	indices := []int{0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7}
	return verts, indices
}

func TestHidden_shadow_map_bias_acne(t *testing.T) {
	verts, idx := shadowTestScene()
	sm := NewShadowMap(V3(0, 1, 0), V3(0, 0, 0), 6, 128, 0.001)
	sm.RenderDepth(verts, idx, Identity())

	if got := sm.Sample(V3(2, 0, 0), V3(0, 1, 0)); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("lit ground point visibility = %.6f, want 1.0 (shadow projection/divide wrong?)", got)
	}
	if got := sm.Sample(V3(0, 0, 0), V3(0, 1, 0)); math.Abs(got-0.0) > 1e-9 {
		t.Fatalf("ground point under occluder visibility = %.6f, want 0.0", got)
	}
	if got := sm.Sample(V3(0.6, 0, 0), V3(0, 1, 0)); math.Abs(got-0.0) > 1e-9 {
		t.Fatalf("ground point at x=0.6 (under occluder) visibility = %.6f, want 0.0", got)
	}
	if got := sm.Sample(V3(1.3, 0, 0), V3(0, 1, 0)); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("ground point at x=1.3 (outside occluder) visibility = %.6f, want 1.0", got)
	}
	// Shadow acne: a point numerically on/inside the surface must not self-shadow.
	if got := sm.Sample(V3(2, -1e-6, 0), V3(0, 1, 0)); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("shadow acne on ground: visibility = %.6f, want 1.0", got)
	}
	if got := sm.Sample(V3(2, 0, -2), V3(0, 1, 0)); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("shadow acne on ground (z=-2): visibility = %.6f, want 1.0", got)
	}
	// The occluder's own top surface must be lit.
	if got := sm.Sample(V3(0, 2, 0), V3(0, 1, 0)); math.Abs(got-1.0) > 1e-9 {
		t.Fatalf("occluder top self-shadows: visibility = %.6f, want 1.0", got)
	}
	// Bias must not be so large that the contact shadow detaches near the edge.
	if got := sm.Sample(V3(0.8, 0, 0), V3(0, 1, 0)); got > 0.9 {
		t.Fatalf("contact shadow detached at x=0.8 (visibility %.3f, expected fully shadowed)", got)
	}
}

func TestHidden_shadow_map_pcf(t *testing.T) {
	verts, idx := shadowTestScene()
	sm := NewShadowMap(V3(0, 1, 0), V3(0, 0, 0), 6, 128, 0.001)
	sm.RenderDepth(verts, idx, Identity())

	// Independent re-implementation of the documented PCF sampling contract.
	expectedSample := func(p, n Vec3) float64 {
		q := p
		if sm.NormalBias != 0 {
			nn := n.Normalize()
			if nn.LengthSq() > 0 {
				q = p.Add(nn.Mul(sm.NormalBias))
			}
		}
		clip := sm.LightVP.MulVec4(V4(q.X, q.Y, q.Z, 1))
		if clip.W <= 1e-12 {
			return 1.0
		}
		ndc := clip.XYZ().Div(clip.W)
		if ndc.X < -1 || ndc.X > 1 || ndc.Y < -1 || ndc.Y > 1 || ndc.Z < -1 || ndc.Z > 1 {
			return 1.0
		}
		depth := ndc.Z*0.5 + 0.5 - sm.Bias
		u := ndc.X*0.5 + 0.5
		v := 1.0 - (ndc.Y*0.5 + 0.5)
		baseX := int(math.Floor(u * float64(sm.Size)))
		baseY := int(math.Floor(v * float64(sm.Size)))
		lit := 0.0
		for dy := -1; dy <= 1; dy++ {
			for dx := -1; dx <= 1; dx++ {
				ix := baseX + dx
				iy := baseY + dy
				if ix < 0 {
					ix = 0
				}
				if ix > sm.Size-1 {
					ix = sm.Size - 1
				}
				if iy < 0 {
					iy = 0
				}
				if iy > sm.Size-1 {
					iy = sm.Size - 1
				}
				if depth <= sm.Depth[iy*sm.Size+ix] {
					lit++
				}
			}
		}
		return lit / 9.0
	}

	fractional := 0
	checked := 0
	for xi := 0; xi < 24; xi++ {
		x := 0.75 + float64(xi)*0.025
		for zi := -2; zi <= 2; zi++ {
			z := float64(zi) * 0.1
			p := V3(x, 0, z)
			n := V3(0, 1, 0)
			got := sm.Sample(p, n)
			want := expectedSample(p, n)
			if math.Abs(got-want) > 1e-9 {
				t.Fatalf("Sample(%v) = %.6f, want %.6f (3x3 PCF contract mismatch)", p, got, want)
			}
			scaled := got * 9.0
			if math.Abs(scaled-math.Round(scaled)) > 1e-6 {
				t.Fatalf("Sample(%v)=%.6f is not a multiple of 1/9; PCF may not average 9 taps", p, got)
			}
			if got > 0.01 && got < 0.99 {
				fractional++
			}
			checked++
		}
	}
	if fractional == 0 {
		t.Fatalf("PCF scan across the shadow edge produced no fractional visibility values (checked %d points); single-tap shadowing?", checked)
	}
}

// Reference PPM (64x48 binary P6, gzip+base64) produced by the reference oracle.
const t2ReferencePPMGzipB64 = "H4sIAAAAAAAA/+yVbUwbdRzH7/+/610f0BVZNkgKAxEWfUNCOrL4EGOmCzObmplsYzOsyogPJWzEboa6WaHqZnSJTN+YWInNNCmlxK0PTo92+G9J2+V69oboeNL4xnf6ghe+xdwdKw8pvT+0Xhdzl88LQpr28/39f//vvdBmbLPWW/caW/fsMT52qEtDQ0NDQ0NDQ0NDQ2UyvJDhhbJrYHLs6FOycHNTjdGgk/8uQNmFcxNmaLLSbKivq6qvq6qq1JsMFK2DFAlICBRTZHiBW4s6zjlICCgSMjTcZqJqtjO7qg0125ltJorRQRICqBSBwyLL8dlSCa8GQnHINAXNFdTDDfcdaW90nLIePdD4yIP3V1ZQNCX6A0AUL78RmxVe7w9EfwMDa3fqjz370E/xD/9ZnM8mPjpxqKl2p97AQJIEEBB5IxQvvxGY8gAQEACKBCY92WgxnT1lXfxLWFpaWvz79tlua6PFZNKTlOi//gjwzLcovwV/ozT/F59pGA+c/vP3MDt6+vDTDZYd0vzh+vkrav8xekni4hr8K5TQHwBC3H+duP/NuyoOPGHpfH53++OWproKs7j/oj+464859vz+m4mwKX/5CBid2D/VVbRlh776AXq5f+4uDwAE9s4IXa3NavqLESAgSaCjgJ6GBhoyOqijgFyey58hSuGPHQG/f1YiACB3qQyEK5MHhPjg39mu1t1p90lFSuJPEEQuQl7kxxcIo0QKs3CK91/9nYX9R8bCYoS8KZbdCZvd5fH62VgcUx7HX6mCsM4aJVIjY2Gn+wqx9nl1VDgfnRv4cWEQLbgm5vvZmW4fr+SfTaY5lEip6c9J83e6r9h6XLYeV87/3Pe/um7OudHCe/HfBtHChehsX+jn5z5hFd9THq9fZf9UOsPG4h6v3+kestldNrur25d568ay/+VJyT8264hMd36VLCyfTHPByPjlT4fV9JcjoESKjcWDkXFfINT1zS1HZPp8dPbdifkP0Lzr5pyTnTkTnHppeLKAvAwbQ51vXCj68m7Ofx3Hv4j3fiucu/GLk73z9vhM/w933oxMvz7KH/4sWlhe9vd4R4qWL8q//eL1l6+m7WPZM9en+oJTvdduv+bnT3w5ubdveFWFbvjTbAyFew7mUN+/dr/j4MffHffEbVdTr3x9q9ObPPL5xL6BgLmlg42hwvK5Fsr7T3FLowglUsk09x/5Swvgr3my51GHd//719ovBfcNBNp6PeaWDukVgDBGVxK26I8SKV8g1D84dNL+jrmlQ6Z/cEiWx5hbmf05XkiKjYp8gZDH65fxBULqyhflL0eQGhXJ4G3sPeSveEnvYf/yam8hTtndNDQ0/lf8GwAA//+6qBlgDSQAAA=="

func TestHidden_pbr_scene_psnr(t *testing.T) {
	if t2ReferencePPMGzipB64 == "" {
		t.Fatalf("reference image missing in hidden test")
	}
	raw, err := base64.StdEncoding.DecodeString(t2ReferencePPMGzipB64)
	if err != nil {
		t.Fatalf("decode reference: %v", err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("gunzip reference: %v", err)
	}
	refData, err := io.ReadAll(zr)
	if err != nil {
		t.Fatalf("read reference: %v", err)
	}
	_ = zr.Close()
	rw, rh, rpix := parsePPMT2(t, refData)
	if rw != 64 || rh != 48 {
		t.Fatalf("reference dims %dx%d want 64x48", rw, rh)
	}
	cand := RenderCanonicalPBR(64, 48)
	cw, ch, cpix := parsePPMT2(t, cand)
	if cw != rw || ch != rh {
		t.Fatalf("candidate dims %dx%d want %dx%d", cw, ch, rw, rh)
	}
	var mse, sum, sumSq float64
	for i := range rpix {
		d := float64(cpix[i]) - float64(rpix[i])
		mse += d * d
		v := float64(cpix[i])
		sum += v
		sumSq += v * v
	}
	n := float64(len(rpix))
	mse /= n
	mean := sum / n
	std := math.Sqrt(math.Max(0, sumSq/n-mean*mean))
	if std < 12 {
		t.Fatalf("candidate render is nearly blank (std=%.2f mean=%.2f)", std, mean)
	}
	psnr := 10 * math.Log10((255.0*255.0)/mse)
	if psnr < 32.0 {
		t.Fatalf("PSNR = %.2f dB (RMSE %.2f) < 32 dB", psnr, math.Sqrt(mse))
	}
}

var _ = strings.TrimSpace
'''

_T2_CHECKS: list[tuple[str, float]] = [
    ("camera_matrices", 1.5),
    ("clip_near_plane", 1.5),
    ("perspective_uv", 1.5),
    ("raster_coverage_winding", 1.5),
    ("brdf_formulas", 1.5),
    ("brdf_reciprocity_energy", 1.5),
    ("tone_mapping", 1.5),
    ("shadow_map_bias_acne", 1.5),
    ("shadow_map_pcf", 1.5),
    ("pbr_scene_psnr", 1.5),
]


def _grade_t2(workdir: Path) -> list[CheckResult]:
    return grade_with_hidden_go(workdir, _T2_HIDDEN, _T2_CHECKS, timeout=90.0, race=True)


GRAPHICS_TASKS: list[TaskSpec] = [
    TaskSpec(
        id="voxel_csg_raytracer",
        tier="graphics",
        title="CSG ray tracer: interval Booleans, SAH BVH, ray optics, watertight meshing",
        points=20,
        files=_T1_STARTER,
        oracle_files=_T1_ORACLE,
        grade=_grade_t1,
    ),
    TaskSpec(
        id="pbr_shader_rasterizer",
        tier="graphics",
        title="Software rasterizer: clipping, perspective-correct PBR, shadow maps",
        points=15,
        files=_T2_STARTER,
        oracle_files=_T2_ORACLE,
        grade=_grade_t2,
    ),
]
