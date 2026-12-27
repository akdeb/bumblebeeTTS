// Runs tinyasr.wasm (github.com/dkaraush/tinyasr, commit 39021c5) off the main thread.
let x, models, session = 0, rate = 16000, time = 0, rest = new Float32Array(0)
const bytes = ()=>new Uint8Array(x.memory.buffer)
const put = data=>{
  const p = x.tinyasr_alloc(data.length)
  bytes().set(data,p)
  return [p,data.length]
}
const text = p=>{
  const all = bytes(), end = all.indexOf(0,p)
  return new TextDecoder().decode(all.slice(p,end))
}
function checked(make) {
  const err = x.tinyasr_alloc(512)
  bytes()[err] = 0
  const p = make(err), why = text(err)
  x.tinyasr_dealloc(err,512)
  if (!p) throw new Error(why || 'TinyASR failed')
  return p
}
function push(pcm) {
  const p = x.tinyasr_alloc(pcm.length*4)
  new Float32Array(x.memory.buffer,p,pcm.length).set(pcm)
  const events = JSON.parse(text(x.tinyasr_session_push(session,p,pcm.length)))
  x.tinyasr_dealloc(p,pcm.length*4)
  return events
}
// Average the samples that fall in each 16 kHz step. `rest` carries the remainder between calls.
function downsample(pcm) {
  const step = rate/16000, all = new Float32Array(rest.length+pcm.length)
  all.set(rest); all.set(pcm,rest.length)
  const out = new Float32Array(Math.floor(all.length/step))
  for (let i=0;i<out.length;i++) {
    const from = Math.floor(i*step), to = Math.max(from+1,Math.floor((i+1)*step))
    let sum = 0
    for (let j=from;j<to;j++) sum += all[j]
    out[i] = sum/(to-from)
  }
  rest = all.slice(Math.floor(out.length*step))
  return out
}
function end() {
  if (!session) return []
  const events = JSON.parse(text(x.tinyasr_session_finish(session)))
  x.tinyasr_session_free(session)
  session = 0
  return events
}
onmessage = ({data:m})=>{
  try {
    if (m.type==='load') {
      const env = {now:()=>performance.now()/1000}
      x = new WebAssembly.Instance(new WebAssembly.Module(m.wasm),{env}).exports
      const asr = put(new Uint8Array(m.asr)), vad = put(new Uint8Array(m.vad))
      models = checked(err=>x.tinyasr_load(...asr,...vad,err,512))
      x.tinyasr_dealloc(...asr); x.tinyasr_dealloc(...vad)
      postMessage({ready:true})
    } else if (m.type==='start') {
      end()
      rate = m.rate; time = 0; rest = new Float32Array(0)
      const lang = put(new TextEncoder().encode('en\0'))
      session = checked(err=>x.tinyasr_session_new(models,lang[0],x.tinyasr_clock(),0,0,err,512))
      x.tinyasr_dealloc(...lang)
    } else if (m.type==='audio' && session) {
      const pcm = downsample(m.pcm)
      time += pcm.length/16000
      postMessage({events:push(pcm),seconds:time})
    } else if (m.type==='finish') postMessage({events:end(),finished:true})
  } catch (error) { postMessage({error:String(error.message||error)}) }
}
