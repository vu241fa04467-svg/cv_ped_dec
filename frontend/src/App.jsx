import { useEffect, useRef, useState } from 'react'
import './App.css'

const tabs = [
  { id: 'photo', label: 'Photo' },
  { id: 'video', label: 'Video' },
  { id: 'live', label: 'Live Camera' },
]

function App() {
  const [activeTab, setActiveTab] = useState('photo')
  const [backend, setBackend] = useState('hog')
  const [engineLabel, setEngineLabel] = useState('Checking engine…')

  const [imageStatus, setImageStatus] = useState('No image selected.')
  const [imagePreview, setImagePreview] = useState('')
  const [detectedImage, setDetectedImage] = useState('')
  const [imageStats, setImageStats] = useState([])

  const [videoStatus, setVideoStatus] = useState('No video selected.')
  const [videoFileName, setVideoFileName] = useState('')
  const [videoUrl, setVideoUrl] = useState('')
  const [videoStats, setVideoStats] = useState([])

  const [liveStatus, setLiveStatus] = useState('Camera is off.')
  const [liveStats, setLiveStats] = useState([])
  const [liveFrame, setLiveFrame] = useState('')

  const videoRef = useRef(null)
  const liveVideoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const timerRef = useRef(null)

  const stopLive = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
      streamRef.current = null
    }

    const liveVideo = liveVideoRef.current
    if (liveVideo) {
      liveVideo.srcObject = null
    }

    setLiveStatus('Camera is off.')
    setLiveFrame('')
    setLiveStats([])
  }

  useEffect(() => {
    fetch('/api/health')
      .then((res) => res.json())
      .then((data) => {
        const hasYolo = Array.isArray(data.backends) && data.backends.includes('yolo')
        if (hasYolo) {
          setEngineLabel('HOG + SVM • YOLOv8 ready')
        } else {
          setEngineLabel('HOG + SVM ready • YOLOv8 not installed')
          const opt = document.getElementById('backend-select')
          if (opt) {
            const yoloOpt = Array.from(opt.options).find((item) => item.value === 'yolo')
            if (yoloOpt) {
              yoloOpt.disabled = true
              yoloOpt.textContent = 'YOLOv8n (not installed)'
            }
          }
        }
      })
      .catch(() => {
        setEngineLabel('Server offline')
      })

    return () => stopLive()
  }, [])

  const handleImageUpload = async (event) => {
    const file = event.target.files?.[0]
    if (!file) return

    const previewUrl = URL.createObjectURL(file)
    setImagePreview(previewUrl)
    setDetectedImage('')
    setImageStats([])
    setImageStatus('Detecting pedestrians…')

    const formData = new FormData()
    formData.append('image', file)
    formData.append('backend', backend)

    try {
      const res = await fetch('/api/image', { method: 'POST', body: formData })
      const data = await res.json()
      if (!data.ok) throw new Error(data.error || 'Detection failed')

      setDetectedImage(data.image)
      setImageStatus(`✅ Done — ${data.count} pedestrian(s) detected.`)
      setImageStats([
        ['Pedestrians', data.count],
        ['Time', `${data.ms} ms`],
        ['Resolution', `${data.width}×${data.height}`],
        ['Detector', backend.toUpperCase()],
      ])
    } catch (error) {
      setImageStatus(`❌ ${error.message}`)
    }
  }

  const handleVideoProcess = async () => {
    const input = document.getElementById('video-input')
    const file = input?.files?.[0]
    if (!file) {
      setVideoStatus('Please choose a video first.')
      return
    }

    setVideoFileName(file.name)
    setVideoStatus('Processing video… this may take a moment.')
    setVideoStats([])

    const formData = new FormData()
    formData.append('video', file)
    formData.append('backend', backend)

    try {
      const res = await fetch('/api/video', { method: 'POST', body: formData })
      const data = await res.json()
      if (!data.ok) throw new Error(data.error || 'Video processing failed')

      const outputUrl = data.video_url
      setVideoUrl(outputUrl)
      if (videoRef.current) {
        videoRef.current.src = outputUrl
        videoRef.current.load()
      }

      setVideoStatus('✅ Video processed successfully.')
      setVideoStats([
        ['Frames', data.frames],
        ['Time', `${data.seconds}s`],
        ['Detections', data.detections],
        ['Peak per frame', data.peak],
        ['Throughput', `${data.fps} fps`],
      ])
    } catch (error) {
      setVideoStatus(`❌ ${error.message}`)
    }
  }

  const handleLiveStart = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLiveStatus('❌ Camera access is not available in this browser.')
      return
    }

    try {
      stopLive()
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream

      if (liveVideoRef.current) {
        liveVideoRef.current.srcObject = stream
        await liveVideoRef.current.play()
      }

      setLiveStatus('Live detection running…')
      if (canvasRef.current) {
        const canvas = canvasRef.current
        const video = liveVideoRef.current
        timerRef.current = setInterval(async () => {
          if (!video || !canvas || video.readyState < 2) return

          const context = canvas.getContext('2d')
          const width = video.videoWidth || 640
          const height = video.videoHeight || 480
          canvas.width = width
          canvas.height = height
          context.drawImage(video, 0, 0, width, height)

          const dataUrl = canvas.toDataURL('image/jpeg', 0.85)
          const response = await fetch('/api/frame', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: dataUrl, backend }),
          })

          const payload = await response.json()
          if (!payload.ok) {
            setLiveStatus(`❌ ${payload.error || 'Frame detection failed'}`)
            return
          }

          setLiveFrame(payload.image)
          setLiveStats([
            ['Detected', payload.count],
            ['Latency', `${payload.ms} ms`],
            ['Mode', backend.toUpperCase()],
          ])
          setLiveStatus('Live detection running…')
        }, 900)
      }
    } catch (error) {
      setLiveStatus(`❌ ${error.message || 'Camera could not be started.'}`)
      stopLive()
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Computer vision</p>
          <h1>Pedestrian Detection</h1>
        </div>
        <span className="engine-badge">{engineLabel}</span>
      </header>

      <main className="main-panel">
        <section className="card toolbar">
          <div className="tab-row">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`tab-button ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => {
                  if (tab.id !== 'live') stopLive()
                  setActiveTab(tab.id)
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <label className="selector">
            <span>Detector</span>
            <select id="backend-select" value={backend} onChange={(e) => setBackend(e.target.value)}>
              <option value="hog">HOG + SVM</option>
              <option value="yolo">YOLOv8n</option>
            </select>
          </label>
        </section>

        {activeTab === 'photo' && (
          <section className="card panel">
            <div className="panel-header">
              <h2>Detect pedestrians in a photo</h2>
            </div>

            <label className="upload-box" htmlFor="image-input">
              <input id="image-input" type="file" accept="image/*" onChange={handleImageUpload} />
              <span>Upload image</span>
            </label>

            <p className="status-text">{imageStatus}</p>
            <div className="stat-row">{imageStats.map(([label, value]) => (
              <div className="stat-pill" key={label}><strong>{value}</strong> {label}</div>
            ))}</div>

            <div className="preview-grid">
              <figure className={`preview-card ${imagePreview ? 'visible' : 'hidden'}`}>
                <figcaption>Input</figcaption>
                <img src={imagePreview} alt="Uploaded input" />
              </figure>

              <figure className={`preview-card ${detectedImage ? 'visible' : 'hidden'}`}>
                <figcaption>Detected output</figcaption>
                <img src={detectedImage} alt="Detected result" />
              </figure>
            </div>
          </section>
        )}

        {activeTab === 'video' && (
          <section className="card panel">
            <div className="panel-header">
              <h2>Detect pedestrians in a video</h2>
            </div>

            <div className="video-controls">
              <label className="upload-box compact" htmlFor="video-input">
                <input id="video-input" type="file" accept="video/*" />
                <span>{videoFileName || 'Upload video'}</span>
              </label>
              <button type="button" className="primary-button" onClick={handleVideoProcess}>Process video</button>
            </div>

            <p className="status-text">{videoStatus}</p>
            <div className="stat-row">{videoStats.map(([label, value]) => (
              <div className="stat-pill" key={label}><strong>{value}</strong> {label}</div>
            ))}</div>

            <div className={`video-panel ${videoUrl ? 'visible' : 'hidden'}`}>
              <video ref={videoRef} controls playsInline src={videoUrl || undefined} />
              {videoUrl && (
                <a className="download-link" href={videoUrl} download>
                  Download result
                </a>
              )}
            </div>
          </section>
        )}

        {activeTab === 'live' && (
          <section className="card panel">
            <div className="panel-header">
              <h2>Real-time detection from your webcam</h2>
            </div>

            <div className="live-actions">
              <button type="button" className="primary-button" onClick={handleLiveStart}>Start camera</button>
              <button type="button" className="secondary-button" onClick={stopLive}>Stop camera</button>
            </div>

            <p className="status-text">{liveStatus}</p>
            <div className="stat-row">{liveStats.map(([label, value]) => (
              <div className="stat-pill" key={label}><strong>{value}</strong> {label}</div>
            ))}</div>

            <div className="live-grid">
              <div className="live-box">
                <video ref={liveVideoRef} autoPlay muted playsInline />
              </div>
              <div className="live-box">
                {liveFrame ? <img src={liveFrame} alt="Live detection output" /> : <div className="placeholder">Live detection preview</div>}
              </div>
            </div>
            <canvas ref={canvasRef} className="hidden-canvas" />
          </section>
        )}
      </main>
    </div>
  )
}

export default App
