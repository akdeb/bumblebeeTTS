// Speech recognition in the visitor's browser with Telegram's TinyASR. It transcribes while
// they talk and spots the end of the sentence, so the words are ready the moment they stop.
const MODELS = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/7a22af6ecb5b28aab96afb92be6b528b079a4d7d/models/'
const MODEL = 'en-es-it-pt.tzf.gz'
const PAUSE = .8, LONGEST = 25   // seconds: send anyway after this much quiet, or this long a turn

const ears = new Worker('ears-worker.js')
let heardEvents = null, ready
const awake = new Promise((resolve,reject)=>{ready={resolve,reject}})
awake.catch(console.error)
ears.onerror = e=>ready.reject(new Error(e.message))
ears.onmessage = ({data})=>{
  if (data.ready) ready.resolve()
  else if (data.error) {
    ready.reject(new Error(data.error))
    console.error(data.error)
  } else heardEvents?.(data)
}

async function fetchModel(name) {
  // Hugging Face marks these no-store, so keep them ourselves: 34 MB once, not once per visit.
  const store = await caches.open('tinyasr').catch(()=>null)
  let response = await store?.match(MODELS+name)
  if (!response) {
    response = await fetch(MODELS+name)
    if (!response.ok) throw new Error(`${name}: ${response.status}`)
    await store?.put(MODELS+name,response.clone()).catch(console.error)
  }
  return new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
Promise.all([fetch('tinyasr.wasm').then(r=>r.arrayBuffer()),fetchModel('silero_vad.onnx.gz'),fetchModel(MODEL)])
  .then(([wasm,vad,asr])=>ears.postMessage({type:'load',wasm,vad,asr},[wasm,vad,asr]))
  .catch(ready.reject)

const TAP = URL.createObjectURL(new Blob([`registerProcessor('tap',class extends AudioWorkletProcessor{
  constructor(){super();this.parts=[];this.size=0}
  process([input]){
    if(input[0]){this.parts.push(input[0].slice());this.size+=input[0].length}
    if(this.size>=sampleRate*.08){
      const all=new Float32Array(this.size);let at=0
      for(const p of this.parts){all.set(p,at);at+=p.length}
      this.port.postMessage(all,[all.buffer]);this.parts=[];this.size=0
    }
    return true
  }
})`],{type:'text/javascript'}))
const tapped = new WeakSet()

// Resolves with one finished sentence. `show` gets the words so far.
window.hear = async (stream, ctx, signal, show) => {
  await awake.catch(()=>{throw new Error('Speech recognition didn’t load. Type a message instead.')})
  if (!tapped.has(ctx)) {
    await ctx.audioWorklet.addModule(TAP)
    tapped.add(ctx)
  }
  signal.throwIfAborted()
  const input = ctx.createMediaStreamSource(stream), tap = new AudioWorkletNode(ctx,'tap',{numberOfOutputs:0})
  return new Promise(resolve=>{
    let said = '', words = '', changed = 0, time = 0, closing = false
    const done = text=>{
      signal.removeEventListener('abort',abort)
      heardEvents = null
      resolve(text)
    }
    const close = ()=>{
      closing = true
      input.disconnect()
      tap.port.onmessage = null
      ears.postMessage({type:'finish'})
    }
    const abort = ()=>{close();done('')}
    signal.addEventListener('abort',abort,{once:true})
    heardEvents = ({events,seconds,finished})=>{
      time = seconds || time
      let partial = '', ended = false
      for (const e of events) {
        const join = list=>(list||[]).map(w=>w.text).join(' ')
        if (e.type==='commit') said = `${said} ${join(e.words)}`.trim()
        else if (e.type==='replace') said = join(e.words)
        else if (e.type==='partial') partial = `${join(e.open)} ${join(e.tail)}`.trim()
        else if (e.type==='eou' && e.p>.5) ended = true
      }
      if (finished) return done(said)
      if (events.some(e=>e.type==='commit'||e.type==='partial')) {
        const now = `${said} ${partial}`.trim()
        if (now!==words) {words=now;changed=time;show(words)}
      }
      if (!closing && words && (ended || time-changed>PAUSE || time>LONGEST)) close()
    }
    ears.postMessage({type:'start',rate:ctx.sampleRate})
    tap.port.onmessage = e=>ears.postMessage({type:'audio',pcm:e.data},[e.data.buffer])
    input.connect(tap)
  })
}
