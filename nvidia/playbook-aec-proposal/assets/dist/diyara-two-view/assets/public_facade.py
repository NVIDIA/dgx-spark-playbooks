"""Glazing profiles and planted terrace edges. Coordinates and section sizes are metres."""
import math
import random

import bpy


def _object(name, vertices, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(material)
    result = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(result)
    return result


def _winding(ring):
    area2 = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(ring, ring[1:] + ring[:1]))
    if abs(area2) < 1e-8:
        raise ValueError("Facade perimeter has zero plan area")
    return 1 if area2 > 0 else -1


def add_mullions(name, rings, material):
    """Follow matching vertices of the glazed loft, including its inclined crown."""
    count = len(rings[0])
    if len(rings) < 2 or count < 3 or any(len(r) != count for r in rings):
        raise ValueError("Facade profiles must have matching closed perimeters")
    first = rings[0]
    perimeter = sum(math.hypot(a[0]-b[0], a[1]-b[1]) for a, b in zip(first, first[1:] + first[:1]))
    # Choosing a divisor puts every centre on a real vertex along the full loft.
    bays = min((n for n in range(3, count + 1) if count % n == 0),
               key=lambda n: abs(perimeter/n - 1.5))
    winding = _winding(first)
    vertices, faces = [], []
    for bay in range(bays):
        index = bay * (count // bays)
        start = len(vertices)
        half_width = 0.055 if bay % 4 == 0 else 0.0375
        for ring in rings:
            x, y, z = ring[index]
            prev, after = ring[index-1], ring[(index+1) % count]
            dx, dy = after[0]-prev[0], after[1]-prev[1]
            length = math.hypot(dx, dy)
            tx, ty = winding*dx/length, winding*dy/length
            nx, ny = ty, -tx
            for across, outward in ((half_width,-0.012),(-half_width,-0.012),
                                    (-half_width,0.11),(half_width,0.11)):
                vertices.append((x + tx*across + nx*outward, y + ty*across + ny*outward, z))
        faces.append((start+3,start+2,start+1,start))
        for lower in range(start, len(vertices)-4, 4):
            for i in range(4):
                j = (i+1) % 4
                faces.append((lower+i,lower+j,lower+4+j,lower+4+i))
        top = len(vertices)-4
        faces.append((top,top+1,top+2,top+3))
    return _object(name + " mullions", vertices, faces, material)


def add_terrace_planting(name, ring, terrace_height, leaf_material, podium_radii):
    """Set low shrub clusters on the exposed ledge between the podium glass and slab edge."""
    rx, ry = podium_radii
    winding = _winding(ring)
    rng = random.Random(name)
    vertices, faces = [], []
    to_next = 0.8
    for a, b in zip(ring, ring[1:] + ring[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        if length < 1e-8:
            continue
        tx, ty = dx/length, dy/length
        # Move inside the slab. Keep the whole planted group clear of the glazing.
        while to_next < length:
            x = a[0] + tx*to_next - winding*ty*0.8
            y = a[1] + ty*to_next + winding*tx*0.8
            z = a[2] + (b[2]-a[2])*to_next/length + terrace_height
            to_next += rng.uniform(1.25, 2.05)
            if math.hypot(x/(rx+0.85), y/(ry+0.85)) <= 1.0:
                continue
            # Three overlapping leaf clusters vary the top and break a repeated hedge silhouette.
            for along in (-0.26, 0.0, 0.24):
                cx = x + along*tx + rng.uniform(-0.06, 0.06)
                cy = y + along*ty + rng.uniform(-0.06, 0.06)
                radius = rng.uniform(0.25, 0.40)
                height = rng.uniform(0.35, 0.78)
                start = len(vertices)
                for h, scale in ((0,0.56),(0.36,1.0),(0.72,0.87)):
                    for i in range(8):
                        angle = math.tau*(i+0.24*h)/8
                        r = radius*scale*rng.uniform(0.90, 1.08)
                        vertices.append((cx+r*math.cos(angle), cy+r*math.sin(angle), z+h*height))
                peak = len(vertices)
                vertices.append((cx+0.04,cy-0.03,z+height))
                for i in range(8):
                    j = (i+1) % 8
                    for lower in (start,start+8):
                        faces.append((lower+i,lower+j,lower+8+j,lower+8+i))
                    faces.append((start+16+i,start+16+j,peak))
                faces.append(tuple(range(start+7, start-1, -1)))
        to_next -= length
    if vertices:
        return _object(name + " planting", vertices, faces, leaf_material)
    return None
