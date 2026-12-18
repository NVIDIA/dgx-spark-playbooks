"""Geometry in metres for the 56/43-storey public coordination model."""
from math import cos, pi, sin, sqrt

def area(ring):
    return abs(sum(x*q-y*p for (x,y),(p,q) in zip(ring,ring[1:]+ring[:1])))/2

def floor_outline(row, shapes):
    z = row["elevation_ft"] * .3048
    if row["zone"] in ("A","B"):
        rings = shapes["Tower_"+row["zone"]]["rings"]
        hi = next((i for i,r in enumerate(rings) if r[0][2]>=z),len(rings)-1)
        left, right = rings[max(0,hi-1)], rings[hi]
        dz = right[0][2]-left[0][2]
        t = max(0,min(1,(z-left[0][2])/dz)) if dz else 0
        ring = [(x+t*(p-x),y+t*(q-y)) for (x,y,_),(p,q,_) in zip(left,right)]
    else:
        op=shapes["Shared_Occupied_Podium"]
        ring=[(op["rx"]*cos(i*pi/48),op["ry"]*sin(i*pi/48)) for i in range(96)]
    # The RFP sets the usable concept floor plate area. Keep the UB-03 aspect and centre.
    cx=sum(p[0] for p in ring)/len(ring); cy=sum(p[1] for p in ring)/len(ring)
    scale=sqrt(row["area_sf"]*.09290304/area(ring))
    return [(cx+(x-cx)*scale,cy+(y-cy)*scale) for x,y in ring]

def allocations(program):
    result={row["id"]:0 for row in program["levels"]}
    for tower,counts in program["brief"]["unit_allocation"].items():
        for key,use in (("regular","residential"),("penthouse","penthouse")):
            rows=[r for r in program["levels"] if r["zone"]==tower and r["use"]==use]
            n=counts[key]
            for i,r in enumerate(rows):
                result[r["id"]]=(i+1)*n//len(rows)-i*n//len(rows)
    return result
