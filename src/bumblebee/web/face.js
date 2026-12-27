// Dimensions and contours use the 600 x 617 front reference, with +z toward the viewer.
function createFace(canvas) {
  const T = THREE, pi = Math.PI, {sin, cos, max, min} = Math
  const renderer = new T.WebGLRenderer({canvas, antialias:true, alpha:true})
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(24,1,250,4000)
  const group = (parent,x=0,y=0,z=0) => {
    const g = new T.Group()
    parent.add(g)
    g.position.set(x,y,z)
    return g
  }
  const head = group(scene), frame = group(head,-300,305)
  const draw = (parent,geo,mat,x=0,y=0,z=0) => {
    const mesh = new T.Mesh(geo,mat)
    mesh.position.set(x,-y,z)
    mesh.castShadow=mesh.receiveShadow=!!mat.isMeshStandardMaterial
    parent.add(mesh)
    return mesh
  }
  function texture(w,h,paint) {
    const c = document.createElement('canvas')
    c.width=w; c.height=h
    paint(c.getContext('2d'),w,h)
    return new T.CanvasTexture(c)
  }
  // Linear HDR panorama. Narrow strip lights are several stops brighter than
  // the room, so their reflections stay visible even on dark brushed steel.
  function studio() {
    const w=1024,h=512,rgba=new Float32Array(w*h*4)
    // Horizontal and vertical positions in the panorama, panel size, RGB radiance.
    const cards=[
      [0,.81,1,.17, .46,.54,.74],
      [.57,.65,.105,.185, 7.5,8,9],
      [.686,.71,.125,.046, 15,14,12],
      [.795,.58,.017,.15, 4,3.8,3.6],
      [.84,.57,.06,.12, 1.5,1.7,2.1],
      [.963,.54,.022,.32, 13,16,20],
      [.37,.59,.063,.29, 9,11,14],
      [.21,.76,.26,.09, 5,4.6,3.9],
      [.106,.49,.038,.27, 12,7,3.7],
      [.55,.28,.28,.10, .55,.39,.27],
      [.86,.34,.15,.024, 2,1.7,1.5]
    ]
    for(let y=0;y<h;y++) for(let x=0;x<w;x++) {
      const i=(y*w+x)*4
      rgba[i]=.021;rgba[i+1]=.025;rgba[i+2]=.033;rgba[i+3]=1
      for(const [u,v,width,height,r,g,b] of cards) {
        const dx=Math.abs(x/w-u),dy=Math.abs(y/h-v)
        if(min(dx,1-dx)>width/2 || dy>height/2) continue
        const f=1-.3*dy/height
        rgba[i]+=r*f;rgba[i+1]+=g*f;rgba[i+2]+=b*f
      }
    }
    const env=new T.DataTexture(rgba,w,h,T.RGBAFormat,T.FloatType)
    env.mapping=T.EquirectangularReflectionMapping
    env.needsUpdate=true
    return env
  }
  scene.environment=studio()
  scene.environmentIntensity=.68
  renderer.toneMapping=T.NeutralToneMapping
  renderer.toneMappingExposure=1.04
  renderer.shadowMap.enabled=true
  renderer.shadowMap.type=T.PCFShadowMap
  const key=new T.DirectionalLight(0xffefda,1.6)
  key.position.set(-480,740,580)
  key.castShadow=true
  Object.assign(key.shadow.camera,{left:-360,right:360,top:360,bottom:-360,near:450,far:1630})
  key.shadow.mapSize.set(1536,1536)
  key.shadow.normalBias=1.3
  key.shadow.bias=-.00045
  key.shadow.radius=5
  scene.add(key)
  const fill=new T.DirectionalLight(0xcce4ff,.55)
  fill.position.set(6,1,3)
  scene.add(fill)

  // Handled paint is smoother on broad areas, scuffed and dull around seams.
  // A separate low-frequency height field disturbs reflected softboxes.
  let seed=145
  const random=()=> (seed=seed*16807%2147483647)/2147483647
  function noiseMap(steps) {
    const noise=texture(1024,1024,(ctx,w,h)=>{
      ctx.fillStyle='#808080';ctx.fillRect(0,0,w,h)
      for(const [size,weight] of steps) {
        const layer=document.createElement('canvas')
        layer.width=layer.height=size
        const pixels=layer.getContext('2d').createImageData(size,size)
        for(let i=0;i<pixels.data.length;i+=4) {
          const v=random()*255
          pixels.data.set([v,v,v,255],i)
        }
        layer.getContext('2d').putImageData(pixels,0,0)
        ctx.globalAlpha=weight
        // Wrap the border texels before resampling to hide tiling seams in the bump map.
        const tiled=document.createElement('canvas')
        tiled.width=tiled.height=size+2
        const tile=tiled.getContext('2d')
        for(const dx of [-size,0,size]) for(const dy of [-size,0,size])
          tile.drawImage(layer,dx+1,dy+1)
        ctx.drawImage(tiled,-w/size,-h/size,w+2*w/size,h+2*h/size)
      }
    })
    noise.wrapS=noise.wrapT=T.RepeatWrapping
    return noise
  }
  const waviness=noiseMap([[6,.96],[16,.34],[32,.16],[64,.09],[128,.025],[384,.012]])
  const scuffs=noiseMap([[10,.86],[32,.44],[92,.3],[256,.28],[1024,.23]])
  const scratches=scuffs.image.getContext('2d')
  scratches.globalAlpha=1
  for(let i=0;i<1250;i++){
    const x=random()*1024,y=random()*1024
    scratches.strokeStyle=random()>.3?'#fffd':'#000a'
    scratches.lineWidth=random()*2
    scratches.beginPath()
    scratches.moveTo(x,y)
    scratches.lineTo(x+(random()-.5)*random()*162,y+(random()-.5)*random()*94)
    scratches.stroke()
  }
  const metal=(color,metalness=.81,roughness=.66)=>new T.MeshStandardMaterial({
    color,metalness,roughness,roughnessMap:scuffs,bumpMap:scuffs,bumpScale:.25
  })
  const paint=new T.MeshPhysicalMaterial({
    color:0xffb500,metalness:.28,roughness:.56,roughnessMap:scuffs,
    clearcoat:1,clearcoatRoughness:.31,clearcoatRoughnessMap:scuffs,
    bumpMap:waviness,bumpScale:1.85
  })
  const gold=metal(0xb2690b), edge=metal(0x999ca0,.88,.65),
    steel=metal(0x696d73), dark=metal(0x282a2e,.75,.76), black=metal(0x090b0f,.26,.96),
    brass=metal(0xe6a331,.68), silver=metal(0xc6cbd2,.8,.47)
  const lit=color=>new T.MeshBasicMaterial({color,toneMapped:false})
  const ice=lit(0xcaffff), blue=lit(0x1353c4), cyan=lit(0x48cdff)
  const glass=new T.MeshPhysicalMaterial({
    color:0x10275b,metalness:.15,roughness:.12,clearcoat:1,clearcoatRoughness:.085,
    transparent:true,opacity:.32,depthWrite:false,envMapIntensity:1.8
  })

  const spheres = [new T.SphereGeometry(1,10,6),new T.SphereGeometry(1,48,32)]
  function oval(g,m,x,y,z,rx,ry,rz) {
    const mesh=draw(g,spheres[rx<4?0:1],m,x,y,z)
    mesh.scale.set(rx,ry,rz)
    return mesh
  }
  function disc(g,m,x,y,z,r,d=5,sides=56) {
    const obj=draw(g,new T.CylinderGeometry(r,r,d,r<10 ? min(18,sides) : sides),m,x,y,z)
    obj.rotation.x=pi/2
    return obj
  }
  function rim(g,m,x,y,z,r,t,aspect=1) {
    const obj=draw(g,new T.TorusGeometry(r,t,t<2?6:10,64),m,x,y,z)
    obj.scale.y=aspect
    return obj
  }
  function pipe(g,m,points,r) {
    const path=new T.CatmullRomCurve3(points.map(([x,y,z])=>new T.Vector3(x,-y,z)))
    return draw(g,new T.TubeGeometry(path,points.length*6,r,9),m)
  }
  function bolt(g,x,y,z,r=5) {
    disc(g,black,x,y,z,r+1,3)
    disc(g,edge,x,y,z+2,r,3,6)
    disc(g,black,x,y,z+4,r*.54,1,6)
  }
  // Subdivide the plate faces before bending them around the skull. Keep the
  // bevel normals so the seams catch light as the head turns.
  function plate(g,m,points,z,depth=12,bevel=2,bend=null) {
    const shape=new T.Shape()
    for(const [i,p] of points.entries()) {
      if(!i) shape.moveTo(p[0],-p[1])
      else if(p.length===2) shape.lineTo(p[0],-p[1])
      else if(p.length===4) shape.quadraticCurveTo(p[0],-p[1],p[2],-p[3])
      else shape.bezierCurveTo(p[0],-p[1],p[2],-p[3],p[4],-p[5])
    }
    shape.closePath()
    const source=new T.ExtrudeGeometry(shape,{depth,bevelEnabled:bevel>0,
      bevelSize:bevel,bevelThickness:bevel,bevelSegments:4,curveSegments:12})
    const pos=[],norm=[],uv=[],tint=[]
    const {position,normal}=source.attributes
    function vertex(i) {
      return [position.getX(i),position.getY(i),position.getZ(i),normal.getX(i),normal.getY(i),normal.getZ(i)]
    }
    function emit([x,y,h,nx,ny,nz]) {
      const seam=1-Math.abs(nz)
      const grain=sin(x*93.3+y*764.1)*sin(x*37.1-y*710.2)
      const value=(nz<0 ? .46 : 1)-seam*(.32+grain*.33)
      tint.push(value,value,value)
      if(bend) {
        h+=bend(x,-y)
        nx-=nz*(bend(x+.5,-y)-bend(x-.5,-y))
        ny-=nz*(bend(x,-y-.5)-bend(x,-y+.5))
      }
      pos.push(x,y,h)
      const length=Math.hypot(nx,ny,nz)||1
      norm.push(nx/length,ny/length,nz/length)
      uv.push((x+h*.4)/310,(y+h*.23)/310)
    }
    function tri(a,b,c) {
      if(bend) {
        // Always split the longest edge. Splitting any long edge shreds plates into millions of slivers.
        const span=([u,v])=>(u[0]-v[0])**2+(u[1]-v[1])**2
        const [u,v,w]=[[a,b,c],[b,c,a],[c,a,b]].reduce((m,e)=>span(e)>span(m) ? e : m)
        if(span([u,v])>26**2) {
          const mid=u.map((n,i)=>(n+v[i])*.5)
          tri(u,mid,w);tri(mid,v,w)
          return
        }
      }
      emit(a);emit(b);emit(c)
    }
    for(let i=0;i<position.count;i+=3) tri(vertex(i),vertex(i+1),vertex(i+2))
    source.dispose()
    const geo=new T.BufferGeometry()
    for(const [name,array,size] of [['position',pos,3],['normal',norm,3],['uv',uv,2],['color',tint,3]])
      geo.setAttribute(name,new T.Float32BufferAttribute(array,size))
    m.vertexColors=true
    return draw(g,geo,m,0,0,z-depth)
  }
  const dome=(x,y)=>-.00275*(x-300)**2-.00245*(y-260)**2
    -.000000022*(x-300)**4-.000000019*(y-260)**4
  oval(frame,black,300,302,-32,209,206,145)
  oval(frame,dark,300,430,16,161,130,120)
  oval(frame,black,300,407,58,155,105,93)
  const eyes=[],fins=[],brows=[]
  const haloMap=texture(128,128,ctx=>{
    const gradient=ctx.createRadialGradient(64,64,0,64,64,64)
    for(const [r,a] of [[0,1],[.23,.75],[.5,.3],[1,0]]) gradient.addColorStop(r,'rgba(255,255,255,'+a+')')
    ctx.fillStyle=gradient;ctx.fillRect(0,0,128,128)
  })
  function glow(g,x,y,z,size,color) {
    const o=new T.Sprite(new T.SpriteMaterial({map:haloMap,color,transparent:true,
      blending:T.AdditiveBlending,depthWrite:false}))
    o.scale.set(size,size,1);o.position.set(x,-y,z);g.add(o)
    return o
  }

  // Smooth finish on the thin grille ribs keeps subpixel scratches from sparkling.
  const rib=new T.MeshStandardMaterial({color:0x696d73,metalness:.78,roughness:.44})
  for(const side of [-1,1]) {
    const half=group(frame,side===1?600:0)
    if(side===1) half.scale.x=-1
    // Radio housings and the recessed side vents.
    oval(half,black,95,387,-24,85,111,98)
    oval(half,paint,85,380,-3,80,100,84)
    const ear=group(half,84,-406,81)
    ear.rotation.y=-.32
    const housing=[[-47,-46],[-44,-63,-25,-66],[24,-66],[44,-63,46,-42],[41,39],[37,64,18,66],[-16,66],[-36,64,-41,39]]
    plate(ear,gold,housing,4,46,10)
    // The bevel adds to the front depth. Keep the insert clear of the trim
    // (fronts at 19 and 16 respectively) to prevent z-fighting as the head turns.
    plate(ear,edge,housing,10,14,6)
    plate(ear,black,housing,18,7,1)
    for(let i=-2;i<=2;i++){
      const x=i*17,h=59-i*i*3
      pipe(ear,rib,[[x,-h,19],[x,0,24],[x*.86,h,19]],3.9)
    }
    // Antenna pivot, two-piece fin and cap.
    const pivot=group(half,150,-172,74)
    fins.push(pivot)
    disc(pivot,dark,0,0,-18,42,56,8)
    plate(pivot,steel,[[-27,-24],[12,-27],[29,15],[19,24],[-31,23]],20,40,3)
    for(const x of [-18,12]) for(const y of [-13,14]) bolt(pivot,x,y,24,4)
    plate(pivot,gold,[[-42,-68],[-5,-87],[18,-41],[-24,-23]],7,44,4)
    plate(pivot,paint,[[-39,-68],[-8,-86],[9,-47],[-25,-27]],14,13,3)
    plate(pivot,paint,[[-63,-72],[-74,-98,-56,-117],[-12,-151],[-5,-155,12,-153],
      [16,-142],[0,-116,-3,-93],[-44,-70]],15,38,5)
    plate(pivot,gold,[[-7,-90],[-14,-105,2,-133],[13,-139],[-1,-107,-1,-94]],20,6,1)
    // Forehead, rolled steel trim and a separate brow under the helmet.
    const shell=[[96,342],[65,302,68,207,100,161],[91,227,118,242,169,223],
      [205,212,198,140,174,107],[185,96,236,77],[268,332],
      [210,355,123,269,96,342]]
    plate(half,steel,shell,176,86,8,dome)
    plate(half,paint,shell,185,64,6,dome)
    const brow=group(half,194,-327,134)
    brows.push(brow)
    plate(brow,dark,[[-65,-5],[-29,-26,42,4,63,20],[44,38],[-29,1,-62,17]],20,25,3)
    pipe(brow,edge,[[-59,12,22],[-20,9,23],[40,29,23],[56,30,23]],3)
    // Orbital bearings, iris blades, lens and light spill.
    const socket=group(half,201,-378,113)
    socket.rotation.y=-.22
    disc(socket,black,0,0,0,64,40)
    for(const [r,t,z,m] of [[59,5,17,steel],[52,5,21,dark],[45,3,22,edge],[41,4,24,black]])
      rim(socket,m,0,0,z,r,t)
    const eye=group(socket,0,0,24)
    const lens=group(eye)
    disc(lens,lit(0x011334),0,0,1,38)
    rim(lens,steel,0,0,3,32,2)
    rim(lens,silver,0,0,3,28,1)
    rim(lens,dark,0,0,3,23,1.1)
    rim(lens,blue,0,0,4,35,.4)
    rim(lens,cyan,0,0,5,25,.32)
    for(let i=0;i<28;i++) {
      const a=2*pi*i/28
      const ray=oval(lens,i%3?cyan:ice,16*sin(a),16*cos(a),6,.86,5+random()*2,1)
      ray.rotation.z=a+.22
    }
    disc(lens,cyan,0,0,7,11)
    disc(lens,ice,0,0,9,7.5)
    const cover=oval(socket,glass,0,0,27,40,40,17)
    cover.castShadow=false
    cover.renderOrder=1
    const aura=glow(lens,0,0,36,174,0x0d57ff)
    aura.renderOrder=2
    const core=glow(lens,0,0,38,78,0x33dfff)
    core.renderOrder=3
    const lamp=new T.PointLight(0x227aff,3100,100)
    lamp.position.z=48;socket.add(lamp)
    eyes.push({eye,lens,aura,side,lamp})
    // Cheek rails, links and layered cheek armour.
    const cheekBend=(x,y)=>.57*(x-145)-.0025*(y-420)**2
    plate(half,gold,[[112,336],[138,351],[143,437],[186,517],[225,545],[203,557],
      [155,529,142,496],[111,390]],137,62,6,cheekBend)
    plate(half,paint,[[110,345],[118,333],[124,377,147,411],[133,423],
      [169,518,209,555],[187,548],[153,520,143,482],[110,373]],147,24,3,cheekBend)
    plate(half,steel,[[141,419],[176,440,242,404],[222,483],[165,496]],143,33,4,cheekBend)
    plate(half,edge,[[142,419],[173,436,231,409],[222,424],[161,455,142,431]],153,13,3,cheekBend)
    plate(half,dark,[[155,451],[207,442],[221,467],[171,490]],150,17,3,cheekBend)
    plate(half,edge,[[171,501],[216,475],[239,529],[213,544],[188,532]],145,23,4,cheekBend)
    pipe(half,steel,[[243,413,164],[256,387,148],[274,363,155]],7)
    bolt(half,131,405,147,3)
  }
  // Central spine and the embossed crest.
  const crest=[[236,80],[293,48,364,80],[379,158,353,326],[351,351,300,364],
    [249,351,247,326],[221,158,236,80]]
  plate(frame,dark,crest,192,87,10,dome)
  plate(frame,edge,crest,199,26,7,dome)
  plate(frame,paint,crest,205,25,4,dome)
  plate(frame,steel,[[294,61],[306,61],[307,226],[293,226]],215,12,2,dome)
  plate(frame,gold,[[261,228],[339,228],[329,285],[300,302],[271,285]],215,10,4,dome)
  plate(frame,brass,[[264,229],[336,229],[327,284],[300,298],[273,284]],220,6,2,dome)
  for(const s of [-1,1]){
    const badge=group(frame,s===1?600:0)
    if(s===1) badge.scale.x=-1
    for(const poly of [
      [[275,235],[300,242],[300,251],[278,244]],
      [[278,248],[294,254],[294,262],[280,257]],
      [[280,261],[287,266],[287,281],[283,278]],
      [[290,267],[295,264],[295,279],[300,279],[300,283],[290,283]],
      [[295,286],[300,286],[300,292],[292,290]]
    ]) plate(badge,dark,poly,224,4,.5,dome)
    plate(badge,steel,[[264,358],[293,376],[279,427],[252,448],[242,430]],166,36,3)
    plate(badge,edge,[[267,369],[283,378],[271,416],[257,425]],174,8,1)
  }
  plate(frame,gold,[[278,374],[322,374],[311,403],[289,403]],177,25,3)
  plate(frame,steel,[[289,406],[311,406],[330,457],[270,457]],168,24,4)
  plate(frame,black,[[288,425],[312,425],[324,453],[276,453]],174,6,2)
  // Lower jaw rotates around the rear hinge. The radio diaphragm sits inside it.
  const hinge=group(frame,300,-433,36),jaw=group(hinge,-300,433,-36)
  const chin=(x,y)=>-.004*(x-300)**2-.0015*(y-498)**2
  const guard=[[222,443],[288,485,369,443],[388,458],[367,496],[400,523],
    [371,551,343,564],[257,564],[229,551,200,523],[233,496],[212,458]]
  plate(jaw,dark,guard,183,68,6,chin)
  plate(jaw,edge,guard,192,20,4,chin)
  for(const s of [-1,1]) {
    bolt(jaw,300+s*43,565,180,9)
    pipe(jaw,steel,[[300+s*54,525,190],[300+s*78,531,168],[300+s*92,518,149]],4)
  }
  oval(jaw,black,300,522,188,63,48,24)
  rim(jaw,black,300,522,207,55,7,.79)
  rim(jaw,edge,300,522,214,49,4,.78)
  const bars=[]
  for(let i=-4;i<=4;i++) {
    const x=300+10*i,h=34*Math.sqrt(1-(i/5)**2)
    bars.push(oval(jaw,cyan,x,522,214,2.3,.01,2))
    if(i<4) pipe(jaw,rib,[[x+5,522-h,216],[x+5,522,222],[x+5,522+h,216]],2.7)
  }
  plate(jaw,dark,[[285,513],[315,513],[322,570],[316,586],[284,586],[278,570]],226,38,3)
  plate(jaw,steel,[[287,515],[313,515],[317,567],[283,567]],231,10,2)
  plate(jaw,edge,[[285,573],[315,573],[311,585],[289,585]],229,10,2)

  // The same finishes are shared by plates and round surfaces.
  head.traverse(mesh=>{
    if(mesh.isMesh && mesh.material.vertexColors && !mesh.geometry.attributes.color) {
      const colors=new Float32Array(mesh.geometry.attributes.position.count*3).fill(1)
      mesh.geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3))
    }
  })
  const reduced=matchMedia('(prefers-reduced-motion: reduce)')
  let yaw=0,pitch=0,drag=null,lookX=0,lookY=0,release=0
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId)
    drag=[e.clientX,e.clientY,yaw,pitch];canvas.classList.add('held')
  }
  canvas.onlostpointercapture=()=>{
    drag=null; release=performance.now();canvas.classList.remove('held')
  }
  const clamp=(x,limit=1)=>min(limit,max(-limit,x))
  canvas.onpointermove=e=>{
    if(drag) {
      yaw=clamp(drag[2]+(e.clientX-drag[0])*.005,.62)
      pitch=clamp(drag[3]+(e.clientY-drag[1])*.004,.33)
    }
    lookX=clamp(2*e.clientX/innerWidth-1);lookY=clamp(2*e.clientY/innerHeight-1)
  }
  canvas.onpointerleave=()=>{lookX=lookY=0}
  function resize() {
    const w=canvas.clientWidth,h=canvas.clientHeight
    renderer.setPixelRatio(min(2,devicePixelRatio,1450/min(w,h)))
    renderer.setSize(w,h,false)
    camera.aspect=w/h
    camera.position.z=110+max(723,670/camera.aspect)/(2*Math.tan(pi/15))
    camera.updateProjectionMatrix()
  }
  new ResizeObserver(resize).observe(canvas)
  resize()
  let amplitude=0,previous=0,framing=0,frames=0,frameSum=0
  return function update(now,state,volume,bands,captionHeight) {
    const t=now/1000,dt=min(.1,t-previous),motion=reduced.matches?0:1
    previous=t
    const ease=1-Math.exp(-dt*6)
    if(!drag&&now-release>250) {
      const attention=state==='thinking' ? -.14 : 0
      yaw+=(motion*(.08*sin(t*.84)+.054*sin(t*1.52)+.18*lookX+attention)-yaw)*ease
      pitch+=(motion*(.035*sin(t*1.35)+.09*lookY)-pitch)*ease
    }
    amplitude+=(volume-amplitude)*(1-Math.exp(-dt*(volume>amplitude?35:15)))
    const thinking=state==='thinking', listening=state==='listening'
    head.rotation.set(pitch+motion*(amplitude*.055-(listening ? .048 : 0)),yaw,
      motion*(.033*sin(t*.73)+(thinking ? .09 : 0)))
    // Leave room below the grille for live captions, including wrapped replies.
    const room=max(0,captionHeight+20-max(0,canvas.clientHeight-canvas.clientWidth)*.4)
    const target=captionHeight ? min(.4,room/canvas.clientHeight) : 0
    framing+=(target-framing)*(motion ? 1-Math.exp(-dt*16) : 1)
    head.scale.setScalar(1-framing)
    head.position.x=-85*sin(yaw)
    head.position.y=framing*315+motion*(4*sin(t*1.43)-amplitude*4)
    hinge.rotation.x=.15*amplitude
    hinge.position.y=-433-6*amplitude
    bars.forEach((bar,i)=>{
      const targetHeight=(bands[i]||0)*24
      const rate=targetHeight>bar.scale.y ? 28 : 12
      bar.scale.y+=(targetHeight-bar.scale.y)*(1-Math.exp(-dt*rate))
      bar.visible=bar.scale.y>.6
    })
    const blink=motion*max(0,1-Math.abs(t%5.7-4.4)*9)
    const gaze=motion*(lookX+.39*Math.tanh(5*sin(t*1.63)+3*sin(t*3.32)))
    eyes.forEach(({eye,lens,aura,side,lamp},i)=>{
      const aim=thinking?-.7:lookY
      eye.position.x+=(-side*gaze*4-eye.position.x)*ease
      eye.position.y+=(-aim*4-eye.position.y)*ease
      lens.scale.y=1-blink*.96
      lens.rotation.z=side*(.06*sin(t*1.1)*motion+.15*amplitude)
      aura.material.opacity=(.95+.33*amplitude-blink*.86)
      lamp.intensity=2900*(1-blink*.95)+amplitude*1900
      brows[i].position.y+=(-327+motion*((listening?6:0)+amplitude*5-11*blink+(thinking?side*8:0))-brows[i].position.y)*ease
      fins[i].rotation.z=motion*(.025*sin(2*t+i)+amplitude*.055+(listening ? .12 : 0))
    })
    // Keep the full detail on high-DPI screens when there is frame budget.
    if(dt>0 && !document.hidden) {
      frameSum+=dt
      if(++frames===30) {
        const ratio=renderer.getPixelRatio()
        if(frameSum>1 && ratio>1.25) renderer.setPixelRatio(max(1.25,ratio*.83))
        frames=frameSum=0
      }
    }
    renderer.render(scene,camera)
  }
}
