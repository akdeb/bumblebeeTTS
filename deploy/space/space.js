// Calls go through Gradio's client so each visitor's own free GPU allowance is used.
const connecting = import('https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js')
  .then(({Client}) => Client.connect(location.origin + location.pathname))
connecting.catch(console.error)

const encode = blob => new Promise((resolve,reject)=>{
  const reader = new FileReader()
  reader.onload = ()=>resolve(reader.result.split(',')[1])
  reader.onerror = ()=>reject(reader.error)
  reader.readAsDataURL(blob)
})

window.remote = async (path, body) => {
  const client = await connecting
  const input = body instanceof Blob ? {audio:await encode(body)} : {body}
  try {
    return (await client.predict(path,input)).data[0]
  } catch (error) {
    throw new Error(error?.message || 'Lost the signal. Try again.')
  }
}
