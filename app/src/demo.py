"""SafeBox v3: image upload demo. Run with python -m app.src.demo."""
import logging
import os

from PIL import ImageDraw, ImageFont

from app.src.inference import DISPLAY_NAMES, analyze_image, prepare_image
from app.src.runtime import ROOT, runtime_settings

CACHE = ROOT / 'local/cache/gradio-demo'
os.environ.setdefault('GRADIO_TEMP_DIR', str(CACHE))
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
runtime_settings()

VISIBLE_NAMES = DISPLAY_NAMES
COLORS = {0: '#2563eb', 1: '#eab308', 2: '#16a34a', 3: '#9333ea', 4: '#ea580c'}
LOGGER = logging.getLogger(__name__)


def annotate(image, detections):
    """Draw only presentation classes; preserve all detections upstream."""
    output = image.copy()
    draw = ImageDraw.Draw(output)
    font_size = max(14, round(max(output.size) / 65))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    stroke = max(2, round(max(output.size) / 400))
    label_regions = []
    for detection in detections:
        cls = detection['class_id']
        if cls not in VISIBLE_NAMES:
            continue
        box = detection['bbox']
        x1, y1, x2, y2 = (box[key] for key in ('x1', 'y1', 'x2', 'y2'))
        x1, x2 = [max(0, min(output.width - 1, float(x))) for x in (x1, x2)]
        y1, y2 = [max(0, min(output.height - 1, float(y))) for y in (y1, y2)]
        if x2 <= x1 or y2 <= y1:
            continue
        color, label = COLORS[cls], VISIBLE_NAMES[cls]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        bounds = draw.textbbox((0, 0), label, font=font)
        tw, th = bounds[2] - bounds[0] + 10, bounds[3] - bounds[1] + 8
        tx = max(0, min(x1, output.width - tw))
        ty = max(0, y1 - th)
        for _ in range(len(label_regions) + 1):
            if not any(tx < bx2 and tx + tw > bx1 and ty < by2 and ty + th > by1
                       for bx1, by1, bx2, by2 in label_regions):
                break
            ty = min(output.height - th, ty + th + 2)
        label_regions.append((tx, ty, tx + tw, ty + th))
        draw.rectangle((tx, ty, min(output.width, tx + tw), ty + th), fill=color)
        draw.text((tx + 5, ty + 4 - bounds[1]), label, fill='white' if cls != 1 else '#111827', font=font)
    return output


class Detector:
    """Adapt the public inference function to the Gradio image output."""

    def detect(self, image):
        image = prepare_image(image)
        # Keep browser uploads bounded while retaining the image aspect ratio.
        image.thumbnail((4096, 4096))
        payload = analyze_image(image)
        return annotate(image, payload['detections']), payload


def build_demo(detector):
    import gradio as gr

    def predict(image):
        if image is None:
            raise gr.Error('Envie uma imagem para analisar.')
        try:
            return detector.detect(image)
        except Exception:
            LOGGER.exception('Falha ao analisar imagem')
            raise gr.Error('Não foi possível analisar a imagem. Tente outra foto.') from None

    with gr.Blocks(title='SafeBox EPI', analytics_enabled=False,
                   delete_cache=(3600, 3600)) as demo:
        gr.Markdown('# SafeBox EPI\nEnvie uma foto para identificar pessoas, capacetes, coletes, máscaras e óculos de proteção.')
        with gr.Row():
            source = gr.Image(label='Sua imagem', type='pil', sources=['upload'], height=480)
            result = gr.Image(label='Resultado', type='pil', format='png', interactive=False, height=480)
            payload = gr.JSON(label='Detecções (JSON)')
        with gr.Row():
            submit = gr.Button('Analisar imagem', variant='primary')
            gr.ClearButton([source, result, payload], value='Limpar')
        submit.click(predict, inputs=source, outputs=[result, payload],
                     api_name='analisar', concurrency_limit=1, show_progress='minimal')
    return demo


def main():
    import gradio as gr
    logging.basicConfig(level=logging.INFO)
    CACHE.mkdir(parents=True, exist_ok=True)
    detector = Detector()
    demo = build_demo(detector)
    demo.queue(max_size=8, default_concurrency_limit=1)
    demo.launch(server_name='127.0.0.1', server_port=7860, share=True,
                max_file_size='20mb', show_error=False, theme=gr.themes.Soft(),
                footer_links=[], blocked_paths=[str(ROOT / name) for name in
                    ['models', 'data', 'configs', 'outputs', '.aws', '.codex', '.agents', '.git']])


if __name__ == '__main__':
    main()
