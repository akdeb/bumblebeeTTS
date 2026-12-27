const $ = selector => document.querySelector(selector)
const play = $('#play'), talk = $('#talk'), keyboard = $('#keyboard'), form = $('form')
const caption = $('#caption'), message = $('#message'), sound = $('#sound'), expand = $('#expand')
const standalone = location.protocol === 'file:'
const historyPairs = [], bands = new Float32Array(9)
let state = 'idle', muted = false, last = null, session = null, timer
let ctx, output, analyser, samples, spectrum
let render
try {
  render = createFace($('#face'))
} catch (error) {
  console.error(error)
  caption.textContent = 'Enable WebGL 2 to see the face.'
}

function label(button, name, switched) {
  button.title = name
  button.setAttribute('aria-label',name)
  button.classList.toggle('switched',switched)
}

function status(next, text = '') {
  clearTimeout(timer)
  state = next
  caption.textContent = text
  const active = next !== 'idle'
  talk.classList.toggle('active',active)
  $('#talk span').textContent = active ? (session?.stream ? 'End chat' : 'Stop') : 'Start talking'
  play.disabled = keyboard.disabled = active
}

function animate(now) {
  let level = 0
  if (state === 'speaking') {
    analyser.getFloatTimeDomainData(samples)
    analyser.getByteFrequencyData(spectrum)
    let energy = 0
    for (const value of samples) energy += value * value
    level = Math.min(1,Math.max(0,(Math.sqrt(energy/samples.length)-.016)*5.2))
    for (let i=0; i<bands.length; i++) {
      const bin = Math.round((320+i*390)*analyser.fftSize/ctx.sampleRate)
      bands[i] = level*spectrum[bin]/255
    }
  } else bands.fill(0)
  render?.(now,state,level,bands,caption.offsetHeight)
  requestAnimationFrame(animate)
}
requestAnimationFrame(animate)

function prepareAudio() {
  if (!ctx) {
    ctx = new AudioContext()
    output = ctx.createGain()
    output.gain.value = muted ? 0 : 1
    analyser = ctx.createAnalyser()
    analyser.fftSize = 1024
    analyser.smoothingTimeConstant = .42
    samples = new Float32Array(analyser.fftSize)
    spectrum = new Uint8Array(analyser.frequencyBinCount)
    analyser.connect(output).connect(ctx.destination)
  }
  return ctx.resume()
}

function cancel(note = '') {
  session?.abort()
  session = null
  status('idle', note)
  if (note) timer = setTimeout(()=>caption.textContent='',6500)
}

async function run(task) {
  if (session) return
  const token = session = new AbortController()
  status('thinking', 'Tuning in…')
  try {
    await prepareAudio()
    token.signal.throwIfAborted()
    await task(token)
    if (session === token) cancel()
  } catch (err) {
    if (token.signal.aborted) return
    console.error(err)
    cancel(err.name === 'NotAllowedError' ? 'Allow microphone access or type a message.' : err.message)
  }
}

async function post(token, path, body) {
  if (window.remote) {
    const result = await window.remote(path,body)
    token.signal.throwIfAborted()
    return result
  }
  let response, result
  try {
    response = await fetch(path, {
      method:'POST', signal:token.signal, headers:{'X-Bee':'1'},
      body:body instanceof Blob ? body : JSON.stringify(body)
    })
    result = await response.json()
  } catch (err) {
    if (token.signal.aborted) throw err
    throw new Error(['127.0.0.1','localhost'].includes(location.hostname)
      ? 'Lost connection to Bumblebee. Open Bumblebee.command and leave Terminal running.'
      : 'Lost connection to Bumblebee. Try again.')
  }
  if (!response.ok) throw new Error(result.error || 'Voice unavailable.')
  return result
}

async function speak(token, recording) {
  const {signal} = token
  signal.throwIfAborted()
  const source = ctx.createBufferSource()
  source.buffer = recording.buffer
  source.connect(analyser)
  last = recording
  label(play,'Replay',true)
  status('speaking',recording.reply)
  await new Promise(resolve=>{
    const stop = ()=>source.stop()
    source.onended = ()=>{
      signal.removeEventListener('abort',stop)
      source.disconnect()
      resolve()
    }
    signal.addEventListener('abort',stop,{once:true})
    source.start()
  })
}

async function turn(token, text) {
  status('thinking',text ? 'Thinking…' : 'Tuning in…')
  const {audio,reply} = await post(token,'/turn',text ? {text,history:historyPairs} : {sample:true})
  const bytes = Uint8Array.from(atob(audio), c=>c.charCodeAt(0))
  const buffer = await ctx.decodeAudioData(bytes.buffer)
  token.signal.throwIfAborted()
  if (text) {
    historyPairs.push([text,reply])
    if (historyPairs.length>3) historyPairs.shift()
  }
  await speak(token,{buffer,reply})
}

// Record only while awaiting a turn. Refresh quiet recordings so an idle
// microphone never accumulates an unbounded upload.
function listen(token) {
  const {stream,signal} = token
  const recorder = new MediaRecorder(stream,{audioBitsPerSecond:64000})
  const input = ctx.createMediaStreamSource(stream)
  const meter = ctx.createAnalyser()
  meter.fftSize = 2048
  const frame = new Float32Array(meter.fftSize)
  input.connect(meter)
  status('listening','Listening…')
  return new Promise((resolve,reject)=>{
    const chunks = []
    let loud=0, started=0, quiet=0, floor=.004
    const start = performance.now()
    const stop = ()=>{
      clearInterval(poll)
      input.disconnect()
      if (recorder.state !== 'inactive') recorder.stop()
    }
    const poll = setInterval(()=>{
      meter.getFloatTimeDomainData(frame)
      const rms = Math.sqrt(frame.reduce((n,x)=>n+x*x,0)/frame.length)
      const now = performance.now()
      if (!started) {
        if (rms < floor*3) floor = floor*.94 + rms*.06
        loud = rms>Math.max(.012,floor*3) ? loud+1 : 0
        if (loud>=3) {
          started=now
          caption.textContent='I’m listening…'
        } else if (now-start>15000) stop()
      } else {
        quiet = rms<Math.max(.008,floor*2) ? quiet+1 : 0
        if (quiet>=19 || now-start>=22500) stop()
      }
    },40)
    recorder.ondataavailable = e=>chunks.push(e.data)
    recorder.onstop = ()=>{
      signal.removeEventListener('abort',stop)
      clearInterval(poll)
      input.disconnect()
      resolve(started ? new Blob(chunks,{type:recorder.mimeType}) : null)
    }
    recorder.onerror = ()=>{stop();reject(new Error('Recording failed. Try typing instead.'))}
    signal.addEventListener('abort',stop,{once:true})
    try { recorder.start() } catch(error) { stop();reject(error) }
  })
}

async function conversation(token) {
  status('connecting','Waiting for microphone…')
  const stream = await navigator.mediaDevices.getUserMedia({audio:{
    echoCancellation:true, noiseSuppression:true, autoGainControl:true
  }})
  const release = ()=>stream.getTracks().forEach(track=>track.stop())
  if (token.signal.aborted) return release()
  token.stream = stream
  token.signal.addEventListener('abort',release,{once:true})
  stream.getAudioTracks()[0].onended = ()=>cancel('Microphone disconnected.')
  while (!token.signal.aborted) {
    const recording = await listen(token)
    token.signal.throwIfAborted()
    if (!recording) continue
    status('thinking','Transcribing…')
    const {text} = await post(token,'/listen',recording)
    if (text) await turn(token,text.slice(0,300))
  }
}

function toggleForm(open) {
  form.hidden = !open
  $('#controls').hidden = open
  if (open) message.focus()
  else keyboard.focus()
}
function requireServer() {
  if (standalone) cancel('Run “uv run bee face” and open http://127.0.0.1:8848 for live chat.')
  return standalone
}
talk.onclick = ()=> {
  if (session) cancel()
  else if (!requireServer()) run(conversation)
}
keyboard.onclick = ()=>{if (!requireServer()) toggleForm(true)}
$('#close').onclick = ()=>toggleForm(false)
form.onsubmit = e=>{
  e.preventDefault()
  const text = message.value.trim()
  if (!text) return
  message.value=''
  toggleForm(false)
  run(token=>turn(token,text))
}
if (standalone) label(play,'Open a voice clip',false)
play.onclick = ()=>{
  if (last) run(token=>speak(token,last))
  else if (standalone) $('#clip').click()
  else run(token=>turn(token))
}
$('#clip').onchange = e=>{
  const file=e.target.files[0]
  if (file) run(async token=>speak(token,{buffer:await ctx.decodeAudioData(await file.arrayBuffer()),reply:''}))
}
sound.onclick = ()=>{
  muted = !muted
  if (output) output.gain.setTargetAtTime(muted?0:1,ctx.currentTime,.012)
  label(sound,muted?'Unmute':'Mute',muted)
}
expand.hidden = !document.fullscreenEnabled
expand.onclick = ()=>document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
document.onfullscreenchange = ()=>label(expand,document.fullscreenElement?'Exit full screen':'Full screen',!!document.fullscreenElement)
document.addEventListener('keydown',e=>{
  if (e.key==='Escape') {
    if (!form.hidden) toggleForm(false)
    else if (session) cancel()
  }
})
window.addEventListener('pagehide',()=>cancel())
