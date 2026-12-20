# Finding connection targets on the fixed deep slab

This part of `trench_retreat.py` finds **where each new slab cross-section should connect to the original, fixed deep slab**, and what tangent direction it should have at that connection.

After retreat, cross-section `i` generally does **not** pass through the original anchor point `anchor_global[i]`. The code therefore searches along the original anchor curve for the correct intersection.

## Interpolate the original anchor curve and terminal heading

```python
new_radial, new_lon, new_lat, new_direction = offset_curve(end_fit.x)
anchor_interp = CubicSpline(np.arange(len(rows)), anchor_global, axis=0)
heading_interp = CubicSpline(np.arange(len(rows)), v_tail, axis=0)
```

The first line evaluates the retreated trench and its local directions using the fitted end-bearing adjustments.

The splines provide continuous interpolation along the original trench-index coordinate `t`:

- `anchor_interp(t)` is a point on the curve where the original terminal segment begins.
- `heading_interp(t)` is the interpolated terminal-segment tangent vector there. Interpolation does not explicitly renormalize this vector.

Here, `t` is a continuous sample index, **not distance or time**. `axis=0` means interpolation proceeds along the sequence of samples, independently for each Cartesian component.

## Define the new cross-section plane

```python
plane = np.cross(new_radial[i], new_direction[i])
```

Despite its name, `plane` is the **normal vector** of the new cross-section plane. That plane contains Earth's centre and is spanned by `new_radial[i]` and `new_direction[i]`.

A Cartesian point `X` lies in this plane when:

```text
dot(plane, X) = 0
```

Consequently:

```python
f = lambda t: float(np.dot(plane, anchor_interp(t)))
```

defines the intersection condition. Solving `f(t) = 0` finds a point on the original anchor curve that lies in the new cross-section.

## Locate and refine an intersection

```python
values = anchor_global @ plane
brackets = [
    (j, j + 1)
    for j in range(len(rows) - 1)
    if values[j] * values[j + 1] <= 0
]
```

Each dot product indicates which side of the plane a sampled anchor occupies. A sign change, or a zero at a sampled endpoint, identifies a candidate interval containing an intersection.

For interior sections:

```python
if not brackets:
    raise ValueError(f'No anchor intersection at trench section {i}')
bracket = min(brackets, key=lambda v: abs((v[0] + v[1]) / 2 - i))
t = brentq(f, *bracket, xtol=1e-12)
```

If several intervals qualify, the code chooses the one whose midpoint is nearest index `i`, then uses Brent's method to refine the intersection. The tolerance applies to the sample-index coordinate `t`, not to a distance in metres.

This search detects intersections bracketed by sampled values. It does not guarantee detection of every possible spline intersection, such as a tangential contact between samples without a sign change.

## Preserve the original end anchors

```python
if i == 0:
    t = 0.0
elif i == len(rows) - 1:
    t = float(len(rows) - 1)
```

For the first and last cross-sections, the code explicitly selects the original anchor-curve endpoints. The earlier `end_fit` calculation has already aligned those end planes with the anchors, within its numerical tolerance.

## Store the connection position and heading

```python
anchor_targets.append(anchor_interp(t))
heading_targets.append(heading_interp(t))
```

These lists supply the **connection position and tangent** to the subsequent slab fit. That fit projects the target position and heading into each new cross-section and uses them to join the retreated upper slab to the preserved deep terminal segment.

The important distinction is that a new section connects to the **intersection with the original anchor curve**, rather than automatically connecting to the original anchor with the same index.
