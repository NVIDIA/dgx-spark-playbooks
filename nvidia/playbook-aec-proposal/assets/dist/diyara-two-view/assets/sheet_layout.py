"""A2 vector layout for model-derived FreeCAD sheets, in millimetres."""
from xml.etree import ElementTree as ET

INK="#243b43"
ACCENT="#9a7448"

def text(svg,x,y,value,size=3,color=INK):
    item=ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,
                       attrib={"font-family":"sans-serif","font-size":str(size)})
    item.text=str(value)


def panel(svg,box,layers,caption):
    x,y,w,h=box
    points=[pt for lines,_ in layers for line in lines for pt in line]
    if not points:raise ValueError("No live BIM geometry for "+caption)
    xmin,xmax=min(p[0] for p in points),max(p[0] for p in points)
    ymin,ymax=min(p[1] for p in points),max(p[1] for p in points)
    required=max((xmax-xmin)/(w-18),(ymax-ymin)/(h-24))
    scale=next((v for v in (100,125,150,200,250,300,400,500,600,750,1000) if v>=required),None)
    if not scale:raise ValueError("Geometry exceeds the A2 sheet")
    ox=x+w/2-(xmin+xmax)/(2*scale)
    oy=y+(h-12)/2+(ymin+ymax)/(2*scale)
    for lines,stroke in layers:
        for line in lines:
            if len(line)<2:continue
            ET.SubElement(svg,"polyline",fill="none",stroke=stroke,attrib={"stroke-width":"0.23",
                "points":" ".join(f"{ox+a/scale:.3f},{oy-b/scale:.3f}" for a,b in line)})
    if caption=="West elevation":
        for offset,(level,label) in enumerate(((44,"Podium"),(220,"Transition"),(455,"Tower B"),(591,"Tower A"))):
            base_y=oy
            top_y=oy-level*304.8/scale
            dx=x+w-106+21*offset
            for points in ([(dx,base_y),(dx,top_y)],[(dx-2,base_y),(dx+2,base_y)],[(dx-2,top_y),(dx+2,top_y)]):
                ET.SubElement(svg,"polyline",fill="none",stroke=ACCENT,attrib={"stroke-width":".22",
                    "points":" ".join(f"{a:.2f},{b:.2f}" for a,b in points)})
            text(svg,dx+1,top_y-2,f"{level} ft",2.6)
            text(svg,dx-4,base_y+5,label,2.5)
    text(svg,x+4,y+h-7,caption+"    1 : "+str(scale),3.4)
    text(svg,x+4,y+h-2,f"Projected extents   {(xmax-xmin)/1000:,.2f} × {(ymax-ymin)/1000:,.2f} m",2.6)

def write_sheet(directory,code,title,panels):
    svg=ET.Element("svg",xmlns="http://www.w3.org/2000/svg",width="594mm",height="420mm",viewBox="0 0 594 420")
    ET.SubElement(svg,"rect",x="9",y="9",width="576",height="402",fill="none",stroke=INK,attrib={"stroke-width":".35"})
    text(svg,18,24,"DIYARA TOWERS   /   UB-03",4)
    text(svg,18,39,title,7)
    width=558/len(panels)
    for i,(caption,layers) in enumerate(panels):
        panel(svg,(18+i*width,49,width,321),layers,caption)
    ET.SubElement(svg,"line",x1="9",y1="380",x2="585",y2="380",stroke=INK)
    text(svg,18,391,"Concept coordination   /   Dimensions in millimetres   /   Scale applies at A2",3.4)
    text(svg,18,401,"Concept coordination. Engineering, apartment fit-out and statutory approval require separate review.",3)
    text(svg,540,399,code,6)
    path=directory/(code+".svg")
    ET.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)
    return path


