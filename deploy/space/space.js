// Calls go through Gradio's client so each visitor's own free GPU allowance is used.
const connecting = import('https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js')
  .then(({Client}) => Client.connect(location.origin + location.pathname))
connecting.catch(console.error)

window.remote = async (path, body) => {
  const client = await connecting
  const input = body ? {body} : {}
  try {
    return (await client.predict(path,input)).data[0]
  } catch (error) {
    const why = error?.message || ''
    throw new Error(/ZeroGPU|quota/i.test(why)
      ? 'That’s all my free replies for today. Log in to Hugging Face and open me there for more.'
      : why || 'Lost the signal. Try again.')
  }
}
