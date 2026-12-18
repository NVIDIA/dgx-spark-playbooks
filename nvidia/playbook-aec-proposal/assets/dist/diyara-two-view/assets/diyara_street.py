"""Metre-scale foreground assets for the two boulevards in the Diyara concept scene."""
import math

import bpy
from mathutils import Vector


class StreetMesh:
    """Combine an actor's painted panels, flat glass, rubber and trim in one reusable mesh."""
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.face_styles = []
        self.materials = []

    def surface(self, vertices, faces, material, smooth=False):
        start = len(self.vertices)
        self.vertices.extend(tuple(p) for p in vertices)
        if material not in self.materials:
            self.materials.append(material)
        style = (self.materials.index(material), smooth)
        for face in faces:
            self.faces.append(tuple(start+i for i in face))
            self.face_styles.append(style)

    def sections(self, rings, material, smooth=True):
        n = len(rings[0])
        last = (len(rings)-1)*n
        faces = [tuple(reversed(range(n))),tuple(range(last,last+n))]
        for j in range(len(rings)-1):
            for i in range(n):
                a, b = j*n+i, j*n+(i+1)%n
                faces.append((a,b,b+n,a+n))
        self.surface([p for ring in rings for p in ring],faces,material,smooth)

    def oval(self, center, dims, material):
        x,y,z = center
        rx,ry,rz = dims
        rings = []
        for angle in (-89,-58,-30,0,30,58,89):
            phi = math.radians(angle)
            rings.append([(x+rx*math.cos(phi)*math.cos(j*math.tau/12),
                           y+ry*math.cos(phi)*math.sin(j*math.tau/12),z+rz*math.sin(phi)) for j in range(12)])
        self.sections(rings,material)

    def tapered(self, points, material, sides=10):
        # Each station supplies a centre, fore/aft radius, and transverse radius.
        axis = (Vector(points[-1][0])-Vector(points[0][0])).normalized()
        normal = Vector((0,1,0)) if abs(axis.y)<.9 else Vector((0,0,1))
        u = normal.cross(axis).normalized()
        v = axis.cross(u)
        rings = [[Vector(c)+u*rx*math.cos(i*math.tau/sides)+v*ry*math.sin(i*math.tau/sides)
                  for i in range(sides)] for c,rx,ry in points]
        self.sections(rings,material)

    def data(self, name):
        data = bpy.data.meshes.new(name)
        data.from_pydata(self.vertices,[],self.faces)
        data.update()
        for material in self.materials:
            data.materials.append(material)
        for polygon,(index,smooth) in zip(data.polygons,self.face_styles):
            polygon.material_index=index
            polygon.use_smooth=smooth
        return data


def vehicle(paint, trim, glass, alloy, rubber, warm, red, crossover):
    car=StreetMesh()
    # Body sections run rear to front. Narrow corners, a raised beltline and rocker panels catch the sunset.
    stations=((-2.23,.61,.68),(-2.12,.86,.85),(-1.63,.94,.98),(-.6,.96,.99),
              (.75,.955,.94),(1.72,.91,.85),(2.10,.82,.76),(2.23,.59,.65))
    profiles=[]
    for x,w,h in stations:
        profiles.append([(x,-.84*w,.37),(x,.84*w,.37),(x,w,.51),(x,.99*w,h-.08),
                         (x,.84*w,h),(x,-.84*w,h),(x,-.99*w,h-.08),(x,-w,.51)])
    car.sections(profiles,paint)
    height=.13 if crossover else 0.
    cabin=[(-1.61,.80,.97),(-1.14,.73,1.38+height),(-.86,.69,1.52+height),
           (.31,.68,1.53+height),(1.21,.815,.97)]
    def side(p,sign):
        x,w,h=p
        return (x,w*sign,h)
    car.surface([side(p,-1) for p in cabin]+[side(p,1) for p in cabin],
                [(j,j+5,j+6,j+1) for j in range(4)],glass)
    car.surface([side(cabin[j],sign) for sign in (-1,1) for j in (1,2,3)],
                [(0,3,4,1),(1,4,5,2)],paint)
    for sign in (-1,1):
        car.surface([(-1.57,.815*sign,.96),(-1.12,.73*sign,1.37+height),
                     (-.83,.69*sign,1.51+height),(.29,.69*sign,1.51+height),(1.19,.818*sign,.96)],
                    [(0,1,2,3,4)],glass)
        car.tapered([((-.41,.83*sign,.97),.042,.035),((-.47,.70*sign,1.52+height),.046,.036)],trim)
        car.oval((.64,.974*sign,1.01),(.14,.09,.071),paint)
        for x in (-1.06,.36):
            car.oval((x,.959*sign,.81),(.095,.016,.019),alloy)
        for x in (-1.37,1.42):
            y=.93*sign
            for rad,offset,mat in ((.334,0,rubber),(.225,.070,alloy),(.167,.078,trim),(.061,.087,alloy)):
                car.tapered([((x,y+sign*(offset-.055),.35),rad,rad),
                             ((x,y+sign*offset,.35),rad,rad)],mat,24)
            for j in range(6):
                phi=j*math.tau/6
                car.tapered([((x,.999*sign,.35),.017,.017),
                             ((x+.20*math.cos(phi),1.012*sign,.35+.20*math.sin(phi)),.025,.016)],alloy,6)
        car.oval((2.113,.65*sign,.72),(.090,.19,.042),warm)
        car.oval((-2.15,.64*sign,.735),(.073,.18,.046),red)
    car.oval((2.145,0,.54),(.094,.51,.07),trim)
    return car.data("Crossover" if crossover else "Sedan")


def walker(coat, trousers, skin, hair, shoes, phase, long_coat, bag):
    """Pose a weight-bearing leg against a swinging leg and opposite arm for a walking silhouette."""
    m=StreetMesh()
    for sign in (-1,1):
        stride=phase*sign
        hip=(0,sign*.086,.90)
        knee=(.15*stride+.05,sign*.093,.51+.045*max(0,-stride))
        ankle=(.27*stride,sign*.098,.105+.065*max(0,-stride))
        m.tapered([(hip,.096,.088),(knee,.071,.066),(ankle,.044,.046)],trousers)
        m.oval((ankle[0]+.046,ankle[1],ankle[2]-.038),(.126,.056,.058),shoes)
        elbow=(-.102*stride-.027,sign*.19,1.16)
        wrist=(-.208*stride+.045,sign*.196,1.00+.05*abs(stride))
        m.tapered([((.024,sign*.156,1.40),.083,.079),(elbow,.059,.058),(wrist,.043,.044)],coat)
        m.oval((wrist[0]+.006,wrist[1],wrist[2]-.044),(.043,.037,.067),skin)
    m.tapered([((0,0,.76 if long_coat else .89),.139,.171),((.014,0,1.10),.104,.143),
               ((.03,0,1.34),.126,.187),((.033,0,1.445),.081,.124)],coat,14)
    m.oval((.04,0,1.49),(.055,.053,.084),skin)
    m.oval((.056,0,1.614),(.10,.082,.133),skin)
    m.oval((.14,0,1.608),(.035,.029,.036),skin)
    m.oval((.035,0,1.681),(.103,.085,.084),hair)
    if bag:
        m.oval((-.115,.142,.984),(.129,.059,.123),bag)
        m.tapered([((.003,-.122,1.41),.022,.018),((.10,.15,1.06),.018,.016)],bag,6)
    return m.data("Pedestrian in stride")


def furnish(obj, mat, wood, metal, warm):
    def luminous(name,color,power):
        m=mat(name,color,.26)
        bs=m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Emission Color"].default_value=(*color,1)
        bs.inputs["Emission Strength"].default_value=power
        return m

    alloy=mat("Satin alloy wheels",(.42,.45,.47),.23,.83)
    tires=mat("Tyre rubber",(.016,.018,.021),.69)
    auto_glass=mat("Smoked automobile glazing",(.055,.095,.112),.105,.63,.40)
    tail=luminous("Red tail lamp",(1.,.016,.006),3.8)
    paints=[mat("Automotive "+label,rgb,.2,.61,.48) for label,rgb in
            (("pearl",(.61,.59,.52)),("petrol",(.033,.091,.102)),("claret",(.19,.032,.026)),("silver",(.26,.29,.32)))]
    cars=[vehicle(p,metal,auto_glass,alloy,tires,warm,tail,i%2) for i,p in enumerate(paints)]
    parking=[(-32,-47.1,0,2),(-6,-47.1,0,0),(16,-40.8,180,1),(40,-40.8,180,3),
             (-8,41,180,3),(25,46,0,1)]
    for x,y,heading,variant in parking:
        o=obj("Boulevard traffic",cars[variant],True)
        o.location=(x,y,.043)
        o.rotation_euler.z=math.radians(heading)
    cloth=[mat("Wool "+str(i),color,.87) for i,color in enumerate(
        ((.18,.076,.049),(.092,.145,.124),(.047,.064,.099),(.38,.29,.16),(.25,.23,.25)))]
    denim=mat("Dark denim",(.041,.051,.064),.82)
    leather=mat("Leather shoes",(.047,.030,.023),.49)
    skins=[mat("Complexion "+str(i),c,.6) for i,c in enumerate(((.28,.14,.078),(.56,.32,.205),(.16,.077,.042)))]
    hair=mat("Hair",(.044,.030,.024),.73)
    people=[walker(cloth[i],denim,skins[i%3],hair,leather,(-1 if i%2 else 1)*(.68+.07*i),i%2,leather if i%3==0 else None)
            for i in range(len(cloth))]
    placements=[(-27,-30,6,0,.99),(-14,-33,175,1,.98),(-12.8,-33.3,161,4,.94),(-7,-27,-20,2,1.08),
                (4,-24,-65,3,1.02),(5.1,-24.3,-77,0,.96),(14,-30,177,2,1.03),
                (-22,-53,-8,4,.98),(-21,-53,6,1,1.04),(-16.6,-44,84,0,.98),
                (-2,29,156,1,.99),(12,32,13,3,1.03),(13.3,32.3,18,4,.94),(5,55,178,2,1.05)]
    for x,y,angle,i,scale in placements:
        o=obj("Walking pedestrian",people[i],True)
        o.location=(x,y,.058)
        o.rotation_euler.z=math.radians(angle)
        o.scale=(scale,scale,scale)
    return {"cars":len(parking),"pedestrians":len(placements)}
