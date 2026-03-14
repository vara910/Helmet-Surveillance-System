from flask import Flask, Response, render_template_string, jsonify
from .camera.pipeline import VideoCamera

app = Flask(__name__)
camera = VideoCamera(camera_index=0)

INDEX_HTML = """
<!doctype html>
<html>
    <head>
        <title>Helmet Surveillance</title>
        <style> body { font-family: Arial; } #info { margin-top:10px; } </style>
    </head>
    <body>
        <h2>Helmet Surveillance Live</h2>
        <img id="stream" src="/video_feed" width="720" />
        <div id="info"><strong>Latest detections:</strong><pre id="json">connecting...</pre></div>
        <script>
            async function fetchDetections(){
                try{
                    const res = await fetch('/latest');
                    const data = await res.json();
                    document.getElementById('json').innerText = JSON.stringify(data, null, 2);
                }catch(e){
                    document.getElementById('json').innerText = 'error';
                }
            }
            setInterval(fetchDetections, 500);
            fetchDetections();
        </script>
    </body>
</html>
"""


@app.route('/')
def index():
        return render_template_string(INDEX_HTML)


def generate_frames():
        while True:
                frame_bytes = camera.get_frame()
                if frame_bytes:
                        yield (b'--frame\r\n'
                                     b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
def video_feed():
        return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/latest')
def latest():
        return jsonify(camera.get_latest())


if __name__ == '__main__':
        try:
                app.run(host='0.0.0.0', port=5000)
        finally:
                camera.release()