import time, wave
import onnxruntime as ort
import piper

print("ORT providers:", ort.get_available_providers())
text = ("Estoy en un suelo de madera junto a una persona. "
        "Frente a mi hay un robot blanco y morado con una placa en el pecho.")
voice_path = "/home/jetson/MODELS/tts/es/es_ES-davefx-medium.onnx"

for use_cuda in (False, True):
    try:
        t0 = time.time()
        v = piper.PiperVoice.load(voice_path, config_path=voice_path + ".json",
                                  use_cuda=use_cuda)
        load = time.time() - t0
        t1 = time.time()
        with wave.open("/tmp/bench.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(v.config.sample_rate)
            v.synthesize(text, w)
        synth = time.time() - t1
        sess = getattr(v, "session", None) or getattr(v, "model", None)
        prov = sess.get_providers() if hasattr(sess, "get_providers") else "?"
        print("use_cuda=%s: load=%.2fs synth=%.2fs providers=%s"
              % (use_cuda, load, synth, prov))
    except Exception as e:
        print("use_cuda=%s: FAILED -> %s: %s" % (use_cuda, type(e).__name__, e))
