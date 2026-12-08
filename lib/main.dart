import 'dart:async';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

// ======================================================================
//  KONFIGURASI
// ======================================================================
const modelAsset = 'lib/model/yolov8n.tflite';
const personClassId = 0; // COCO: 0 = person
const scoreThreshold = 0.45;
const iouThreshold = 0.5;
const crowdThreshold = 5; // >= jumlah ini => "Kepadatan Tinggi"
const inferenceThreads = 4;

// Webcam laptop = kamera depan. Ganti ke .back kalau mau kamera belakang.
const preferredLens = CameraLensDirection.front;

// ---- Warna (setara kelas Tailwind di versi HTML) ----
const slate900 = Color(0xFF0F172A);
const slate800 = Color(0xFF1E293B);
const slate700 = Color(0xFF334155);
const slate600 = Color(0xFF475569);
const slate500 = Color(0xFF64748B);
const slate400 = Color(0xFF94A3B8);
const slate300 = Color(0xFFCBD5E1);
const blue400 = Color(0xFF60A5FA);
const blue600 = Color(0xFF2563EB);
const green400 = Color(0xFF4ADE80);
const green500Alpha = Color(0x3322C55E); // green-500/20
const red400 = Color(0xFFF87171);
const red500Alpha = Color(0x33EF4444); // red-500/20

// ======================================================================
//  DETEKTOR (jalan di isolate terpisah supaya UI tidak patah-patah)
// ======================================================================

class Det {
  Det(this.rect, this.score);
  final Rect rect; // koordinat ternormalisasi 0..1 pada gambar tegak
  final double score;
}

class DetectResult {
  DetectResult(this.dets, this.frameW, this.frameH, this.ms);
  final List<Det> dets;
  final double frameW; // dimensi gambar tegak (setelah rotasi)
  final double frameH;
  final int ms;
}

class Detector {
  Isolate? _isolate;
  SendPort? _send;

  Future<Map> _request(Map msg) async {
    final rp = ReceivePort();
    _send!.send({...msg, 'reply': rp.sendPort});
    final res = await rp.first as Map;
    rp.close();
    return res;
  }

  /// Mengembalikan ringkasan tensor model; melempar String kalau gagal.
  Future<String> init(Uint8List model) async {
    final boot = ReceivePort();
    _isolate = await Isolate.spawn(_detectorEntry, boot.sendPort);
    _send = await boot.first as SendPort;
    final res = await _request({
      'cmd': 'init',
      'model': TransferableTypedData.fromList([model]),
      'threads': inferenceThreads,
    });
    if (res['ok'] != true) throw res['error'] as String;
    return res['info'] as String;
  }

  Future<DetectResult> detect(
      Uint8List nv21, int w, int h, int stride, int rotation) async {
    final res = await _request({
      'cmd': 'frame',
      'bytes': TransferableTypedData.fromList([nv21]),
      'w': w,
      'h': h,
      'stride': stride,
      'rot': rotation,
    });
    if (res['ok'] != true) throw res['error'] as String;
    final flat = (res['dets'] as List).cast<double>();
    final dets = <Det>[];
    for (var i = 0; i + 4 < flat.length; i += 5) {
      dets.add(Det(
        Rect.fromLTRB(flat[i], flat[i + 1], flat[i + 2], flat[i + 3]),
        flat[i + 4],
      ));
    }
    return DetectResult(dets, (res['uw'] as int).toDouble(),
        (res['uh'] as int).toDouble(), res['ms'] as int);
  }

  Future<void> close() async {
    try {
      if (_send != null) {
        await _request({'cmd': 'close'}).timeout(const Duration(seconds: 2));
      }
    } catch (_) {}
    _isolate?.kill(priority: Isolate.immediate);
  }
}

void _detectorEntry(SendPort toMain) {
  final port = ReceivePort();
  toMain.send(port.sendPort);
  _Engine? engine;

  port.listen((dynamic raw) {
    final msg = raw as Map;
    final reply = msg['reply'] as SendPort;
    try {
      switch (msg['cmd']) {
        case 'init':
          final bytes = (msg['model'] as TransferableTypedData)
              .materialize()
              .asUint8List();
          engine = _Engine(bytes, msg['threads'] as int);
          reply.send({'ok': true, 'info': engine!.info});
        case 'frame':
          final bytes = (msg['bytes'] as TransferableTypedData)
              .materialize()
              .asUint8List();
          reply.send(engine!.run(bytes, msg['w'] as int, msg['h'] as int,
              msg['stride'] as int, msg['rot'] as int));
        case 'close':
          engine?.close();
          reply.send({'ok': true});
          port.close();
      }
    } catch (e) {
      reply.send({'ok': false, 'error': '$e'});
    }
  });
}

enum _K { f32, i8, u8, i16, unsupported }

_K _kindOf(Tensor t) {
  final s = t.type.toString().toLowerCase();
  if (s.contains('float32')) return _K.f32;
  if (s.contains('uint16')) return _K.unsupported;
  if (s.contains('uint8')) return _K.u8;
  if (s.contains('int8')) return _K.i8;
  if (s.contains('int16')) return _K.i16;
  return _K.unsupported;
}

/// Membaca tensor output (float32 / int8 / uint8 / int16) sebagai nilai asli.
class _Reader {
  _Reader(Tensor t)
      : kind = _kindOf(t),
        scale = t.params.scale == 0 ? 1.0 : t.params.scale,
        zp = t.params.zeroPoint {
    if (kind == _K.unsupported) {
      throw 'Tipe tensor output tidak didukung: ${t.type}';
    }
    bd = ByteData.sublistView(t.data);
  }

  final _K kind;
  final double scale;
  final int zp;
  late final ByteData bd;

  double at(int i) {
    switch (kind) {
      case _K.f32:
        return bd.getFloat32(i * 4, Endian.little);
      case _K.i8:
        return (bd.getInt8(i) - zp) * scale;
      case _K.u8:
        return (bd.getUint8(i) - zp) * scale;
      case _K.i16:
        return (bd.getInt16(i * 2, Endian.little) - zp) * scale;
      case _K.unsupported:
        return 0;
    }
  }
}

class _Cand {
  _Cand(this.x1, this.y1, this.x2, this.y2, this.score);
  double x1, y1, x2, y2;
  final double score;
}

class _Engine {
  _Engine(Uint8List model, int threads) {
    final opts = InterpreterOptions()..threads = threads;
    interp = Interpreter.fromBuffer(model, options: opts);
    inT = interp.getInputTensor(0);
    outTs = interp.getOutputTensors();

    final s = inT.shape;
    if (s.length != 4) throw 'Input model harus 4 dimensi, dapat $s';
    nchw = s[1] == 3 && s[3] != 3;
    inH = nchw ? s[2] : s[1];
    inW = nchw ? s[3] : s[2];
    inKind = _kindOf(inT);
    if (inKind == _K.unsupported) {
      throw 'Tipe tensor input tidak didukung: ${inT.type}';
    }

    info = 'in ${inT.shape} ${inT.type}'
        ' | out ${outTs.map((t) => '${t.shape} ${t.type}').join(', ')}';
  }

  late final Interpreter interp;
  late final Tensor inT;
  late final List<Tensor> outTs;
  late final bool nchw;
  late final int inH, inW;
  late final _K inKind;
  late final String info;

  // parameter letterbox terakhir
  double _scale = 1;
  int _padX = 0, _padY = 0, _uw = 1, _uh = 1;

  void close() => interp.close();

  Map run(Uint8List yuv, int w, int h, int stride, int rot) {
    final sw = Stopwatch()..start();
    inT.data = _preprocess(yuv, w, h, stride, rot);
    interp.invoke();
    final keep = _nms(_decode());

    double n01(double v) => v < 0 ? 0.0 : (v > 1 ? 1.0 : v);
    final out = <double>[];
    for (final c in keep) {
      out.addAll([
        n01((c.x1 - _padX) / _scale / _uw),
        n01((c.y1 - _padY) / _scale / _uh),
        n01((c.x2 - _padX) / _scale / _uw),
        n01((c.y2 - _padY) / _scale / _uh),
        c.score,
      ]);
    }
    return {
      'ok': true,
      'dets': out,
      'uw': _uw,
      'uh': _uh,
      'ms': sw.elapsedMilliseconds,
    };
  }

  // ---------------------------------------------------------- preprocess

  int _c(double v) => v < 0 ? 0 : (v > 255 ? 255 : v.round());

  Uint8List _preprocess(Uint8List yuv, int w, int h, int stride, int rot) {
    final swap = rot == 90 || rot == 270;
    _uw = swap ? h : w;
    _uh = swap ? w : h;
    _scale = math.min(inW / _uw, inH / _uh);
    final nw = (_uw * _scale).round();
    final nh = (_uh * _scale).round();
    _padX = (inW - nw) ~/ 2;
    _padY = (inH - nh) ~/ 2;

    final plane = inH * inW;
    final total = plane * 3;
    final rgb = Uint8List(total)..fillRange(0, total, 114);
    final uvBase = stride * h;

    for (var oy = 0; oy < nh; oy++) {
      final uy = math.min(_uh - 1, (oy / _scale).floor());
      for (var ox = 0; ox < nw; ox++) {
        final ux = math.min(_uw - 1, (ox / _scale).floor());
        int sx, sy;
        if (rot == 90) {
          sx = uy;
          sy = h - 1 - ux;
        } else if (rot == 180) {
          sx = w - 1 - ux;
          sy = h - 1 - uy;
        } else if (rot == 270) {
          sx = w - 1 - uy;
          sy = ux;
        } else {
          sx = ux;
          sy = uy;
        }
        final yv = yuv[sy * stride + sx];
        final uvIdx = uvBase + (sy >> 1) * stride + (sx & ~1);
        final v = yuv[uvIdx] - 128; // NV21: V dulu, lalu U
        final u = yuv[uvIdx + 1] - 128;
        final r = _c(yv + 1.402 * v);
        final g = _c(yv - 0.344136 * u - 0.714136 * v);
        final b = _c(yv + 1.772 * u);

        final pos = (oy + _padY) * inW + (ox + _padX);
        if (nchw) {
          rgb[pos] = r;
          rgb[plane + pos] = g;
          rgb[2 * plane + pos] = b;
        } else {
          rgb[pos * 3] = r;
          rgb[pos * 3 + 1] = g;
          rgb[pos * 3 + 2] = b;
        }
      }
    }

    // ke tipe data input model
    if (inKind == _K.f32) {
      final f = Float32List(total);
      for (var i = 0; i < total; i++) {
        f[i] = rgb[i] / 255.0;
      }
      return f.buffer.asUint8List();
    }

    final sc = inT.params.scale == 0 ? 1 / 255 : inT.params.scale;
    final zp = inT.params.scale == 0
        ? (inKind == _K.i8 ? -128 : 0)
        : inT.params.zeroPoint;
    int q(int v, int lo, int hi) {
      final x = (v / 255.0 / sc + zp).round();
      return x < lo ? lo : (x > hi ? hi : x);
    }

    switch (inKind) {
      case _K.i8:
        final a = Int8List(total);
        for (var i = 0; i < total; i++) {
          a[i] = q(rgb[i], -128, 127);
        }
        return a.buffer.asUint8List();
      case _K.u8:
        final a = Uint8List(total);
        for (var i = 0; i < total; i++) {
          a[i] = q(rgb[i], 0, 255);
        }
        return a;
      case _K.i16:
        final a = Int16List(total);
        for (var i = 0; i < total; i++) {
          a[i] = q(rgb[i], -32768, 32767);
        }
        return a.buffer.asUint8List();
      default:
        throw 'Tipe input tidak didukung';
    }
  }

  // ------------------------------------------------------------ postprocess

  List<_Cand> _decode() {
    final cands = <_Cand>[];

    if (outTs.length == 1) {
      // Ultralytics mentah: [1, 4+nc, N] atau [1, N, 4+nc]
      final t = outTs[0];
      final s = t.shape;
      final r = _Reader(t);
      final attrsFirst = s[1] < s[2];
      final c = attrsFirst ? s[1] : s[2];
      final n = attrsFirst ? s[2] : s[1];
      double v(int a, int i) => r.at(attrsFirst ? a * n + i : i * c + a);

      for (var i = 0; i < n; i++) {
        final score = v(4 + personClassId, i);
        if (score < scoreThreshold) continue;
        final cx = v(0, i), cy = v(1, i), bw = v(2, i), bh = v(3, i);
        cands.add(_Cand(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, score));
      }
    } else if (outTs.length >= 3) {
      // Gaya Qualcomm AI Hub: boxes [1,N,4] (xyxy), scores [1,N], class_idx [1,N]
      var bi = outTs.indexWhere((t) => t.shape.last == 4);
      if (bi < 0) bi = 0;
      final rest = [
        for (var i = 0; i < outTs.length; i++)
          if (i != bi) i
      ];
      final si = rest.firstWhere(
          (i) => outTs[i].name.toLowerCase().contains('score'),
          orElse: () => rest[0]);
      final ci = rest.firstWhere(
          (i) => outTs[i].name.toLowerCase().contains('class'),
          orElse: () => rest.firstWhere((i) => i != si));

      final boxes = _Reader(outTs[bi]);
      final scores = _Reader(outTs[si]);
      final classes = _Reader(outTs[ci]);
      final n = outTs[bi].shape[outTs[bi].shape.length - 2];

      for (var i = 0; i < n; i++) {
        final score = scores.at(i);
        if (score < scoreThreshold) continue;
        if (classes.at(i).round() != personClassId) continue;
        cands.add(_Cand(boxes.at(i * 4), boxes.at(i * 4 + 1),
            boxes.at(i * 4 + 2), boxes.at(i * 4 + 3), score));
      }
    } else {
      throw 'Format output model tidak dikenali (${outTs.length} output): $info';
    }

    // koordinat ternormalisasi (0..1) -> piksel input
    if (cands.isNotEmpty && cands.every((c) => c.x2 <= 2 && c.y2 <= 2)) {
      for (final c in cands) {
        c.x1 *= inW;
        c.x2 *= inW;
        c.y1 *= inH;
        c.y2 *= inH;
      }
    }
    return cands;
  }

  double _iou(_Cand a, _Cand b) {
    final ix = math.max(0.0, math.min(a.x2, b.x2) - math.max(a.x1, b.x1));
    final iy = math.max(0.0, math.min(a.y2, b.y2) - math.max(a.y1, b.y1));
    final inter = ix * iy;
    final ua = (a.x2 - a.x1) * (a.y2 - a.y1) +
        (b.x2 - b.x1) * (b.y2 - b.y1) -
        inter;
    return ua <= 0 ? 0.0 : inter / ua;
  }

  List<_Cand> _nms(List<_Cand> cands) {
    cands.sort((a, b) => b.score.compareTo(a.score));
    final top = cands.length > 100 ? cands.sublist(0, 100) : cands;
    final keep = <_Cand>[];
    for (final c in top) {
      var ok = true;
      for (final k in keep) {
        if (_iou(c, k) > iouThreshold) {
          ok = false;
          break;
        }
      }
      if (ok) keep.add(c);
    }
    return keep;
  }
}

// ======================================================================
//  UI
// ======================================================================

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Pusat AI ITB - Smart Safety & Crowd Monitoring',
      theme: ThemeData.dark().copyWith(scaffoldBackgroundColor: slate900),
      home: const MonitoringPage(),
    );
  }
}

class MonitoringPage extends StatefulWidget {
  const MonitoringPage({super.key});

  @override
  State<MonitoringPage> createState() => _MonitoringPageState();
}

class _MonitoringPageState extends State<MonitoringPage> {
  CameraController? _controller;
  final Detector _detector = Detector();

  bool _modelReady = false;
  bool _busy = false;
  bool _disposed = false;
  List<Det> _dets = const [];
  double _frameW = 0, _frameH = 0;
  int _ms = 0;
  String _modelInfo = '';
  String? _error;
  CameraLensDirection _lens = preferredLens;
  bool _switching = false;

  static const _orientations = {
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  @override
  void initState() {
    super.initState();
    _initAll();
  }

  Future<void> _initAll() async {
    try {
      final data = await rootBundle.load(modelAsset);
      final info = await _detector
          .init(data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes));
      debugPrint('Model: $info');
      if (!mounted) return;
      setState(() {
        _modelInfo = info;
        _modelReady = true;
      });
    } catch (e) {
      if (mounted) setState(() => _error = 'Model gagal dimuat:\n$e');
      return;
    }
    await _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      final cameras = await availableCameras();
      final cam = cameras.firstWhere(
        (c) => c.lensDirection == _lens,
        orElse: () => cameras.first,
      );
      _lens = cam.lensDirection;
      final controller = CameraController(
        cam,
        ResolutionPreset.medium, // ~640x480 seperti versi web
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.nv21,
      );
      await controller.initialize();
      await controller.startImageStream(_processImage);
      if (!mounted) return;
      setState(() => _controller = controller);
    } catch (e) {
      if (mounted) setState(() => _error = 'Kamera tidak bisa dibuka: $e');
    }
  }

  /// Balik kamera depan <-> belakang.
  Future<void> _switchCamera() async {
    if (_switching) return;
    final old = _controller;
    setState(() {
      _switching = true;
      _error = null;
      _controller = null; // lepas preview lama dulu
      _dets = const [];
    });
    try {
      if (old != null) {
        if (old.value.isStreamingImages) await old.stopImageStream();
        await old.dispose();
      }
    } catch (_) {}
    _lens = _lens == CameraLensDirection.front
        ? CameraLensDirection.back
        : CameraLensDirection.front;
    await _initCamera();
    if (mounted) setState(() => _switching = false);
  }

  int? _rotationDegrees() {
    final c = _controller;
    if (c == null) return null;
    final cam = c.description;
    final dev = _orientations[c.value.deviceOrientation];
    if (dev == null) return null;
    return cam.lensDirection == CameraLensDirection.front
        ? (cam.sensorOrientation + dev) % 360
        : (cam.sensorOrientation - dev + 360) % 360;
  }

  Future<void> _processImage(CameraImage image) async {
    if (_busy || !_modelReady || _disposed) return;
    if (image.planes.length != 1) return; // harus NV21 (1 plane)
    final rot = _rotationDegrees();
    if (rot == null) return;

    _busy = true;
    try {
      final plane = image.planes.first;
      final res = await _detector.detect(
          plane.bytes, image.width, image.height, plane.bytesPerRow, rot);
      if (mounted && !_disposed) {
        setState(() {
          _dets = res.dets;
          _frameW = res.frameW;
          _frameH = res.frameH;
          _ms = res.ms;
        });
      }
    } catch (e) {
      if (mounted && !_disposed) setState(() => _error = 'Inferensi gagal:\n$e');
    } finally {
      _busy = false;
    }
  }

  @override
  void dispose() {
    _disposed = true;
    final c = _controller;
    if (c != null) {
      if (c.value.isStreamingImages) c.stopImageStream();
      c.dispose();
    }
    _detector.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final mirror = _controller?.description.lensDirection ==
        CameraLensDirection.front;
    return Scaffold(
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(24),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 1024),
              child: Column(
                children: [
                  const _Header(),
                  const SizedBox(height: 24),
                  LayoutBuilder(builder: (context, c) {
                    final camera = _CameraCard(
                      controller: _controller,
                      error: _error,
                      dets: _dets,
                      frameW: _frameW,
                      frameH: _frameH,
                      mirror: mirror ?? false,
                      onSwitch: _switching ? null : _switchCamera,
                    );
                    final stats = _StatsCard(
                      personCount: _dets.length,
                      ms: _ms,
                      modelInfo: _modelInfo,
                    );
                    if (c.maxWidth >= 768) {
                      return Row(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Expanded(flex: 2, child: camera),
                          const SizedBox(width: 24),
                          Expanded(flex: 1, child: stats),
                        ],
                      );
                    }
                    return Column(
                      children: [camera, const SizedBox(height: 24), stats],
                    );
                  }),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Header extends StatelessWidget {
  const _Header();

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
          decoration: BoxDecoration(
            color: blue600,
            borderRadius: BorderRadius.circular(999),
          ),
          child: const Text(
            'PUSAT AI ITB | EXHIBITION PROTOTYPE',
            style: TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.bold,
              letterSpacing: 0.8,
              color: Colors.white,
            ),
          ),
        ),
        const SizedBox(height: 8),
        const Text(
          'Smart Safety & Crowd Analytics',
          textAlign: TextAlign.center,
          style: TextStyle(
            fontSize: 30,
            fontWeight: FontWeight.w800,
            color: Colors.white,
          ),
        ),
        const SizedBox(height: 4),
        const Text(
          'Real-time edge detection & occupancy tracking',
          textAlign: TextAlign.center,
          style: TextStyle(fontSize: 14, color: slate400),
        ),
      ],
    );
  }
}

class _CameraCard extends StatelessWidget {
  const _CameraCard({
    required this.controller,
    required this.error,
    required this.dets,
    required this.frameW,
    required this.frameH,
    required this.mirror,
    required this.onSwitch,
  });

  final CameraController? controller;
  final String? error;
  final List<Det> dets;
  final double frameW;
  final double frameH;
  final bool mirror;
  final VoidCallback? onSwitch;

  @override
  Widget build(BuildContext context) {
    final isPortrait =
        MediaQuery.of(context).orientation == Orientation.portrait;

    Widget content;
    if (error != null) {
      content = Center(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: SingleChildScrollView(
            child: Text(error!,
                textAlign: TextAlign.center,
                style: const TextStyle(color: slate400, fontSize: 12)),
          ),
        ),
      );
    } else if (controller == null || !controller!.value.isInitialized) {
      content = const Center(child: CircularProgressIndicator());
    } else {
      final ps = controller!.value.previewSize!; // landscape (w > h)
      final w = isPortrait ? ps.height : ps.width;
      final h = isPortrait ? ps.width : ps.height;
      content = Stack(
        fit: StackFit.expand,
        children: [
          ClipRect(
            child: FittedBox(
              fit: BoxFit.cover,
              child: SizedBox(
                width: w,
                height: h,
                child: CameraPreview(controller!),
              ),
            ),
          ),
          // HUD overlay biru saat ada subjek terdeteksi
          if (dets.isNotEmpty) CustomPaint(painter: _HudPainter()),
          // kotak per orang
          CustomPaint(
            painter: _BoxesPainter(dets, frameW, frameH, mirror),
          ),
          // tombol balik kamera depan/belakang
          Positioned(
            top: 8,
            right: 8,
            child: Material(
              color: Colors.black45,
              shape: const CircleBorder(),
              child: IconButton(
                tooltip: 'Balik kamera',
                icon: const Icon(Icons.cameraswitch, color: Colors.white),
                onPressed: onSwitch,
              ),
            ),
          ),
        ],
      );
    }

    return Container(
      decoration: BoxDecoration(
        color: slate800,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: slate700),
        boxShadow: const [
          BoxShadow(color: Colors.black54, blurRadius: 25, offset: Offset(0, 12)),
        ],
      ),
      clipBehavior: Clip.antiAlias,
      child: AspectRatio(aspectRatio: 4 / 3, child: content),
    );
  }
}

/// Setara strokeRect(50, 50, w - 100, h - 100) di canvas 640x480.
class _HudPainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final scale = size.width / 640;
    final inset = 50 * scale;
    final paint = Paint()
      ..color = blue600
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4 * scale;
    canvas.drawRect(
      Rect.fromLTWH(inset, inset, size.width - inset * 2, size.height - inset * 2),
      paint,
    );
  }

  @override
  bool shouldRepaint(covariant CustomPainter old) => false;
}

/// Menggambar bounding box dengan memperhitungkan BoxFit.cover pada preview.
class _BoxesPainter extends CustomPainter {
  _BoxesPainter(this.dets, this.frameW, this.frameH, this.mirror);

  final List<Det> dets;
  final double frameW;
  final double frameH;
  final bool mirror;

  @override
  void paint(Canvas canvas, Size size) {
    if (dets.isEmpty || frameW <= 0 || frameH <= 0) return;
    final s = math.max(size.width / frameW, size.height / frameH);
    final dx = (size.width - frameW * s) / 2;
    final dy = (size.height - frameH * s) / 2;

    final stroke = Paint()
      ..color = green400
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5;

    for (final d in dets) {
      var l = d.rect.left, r = d.rect.right;
      if (mirror) {
        final nl = 1 - r;
        r = 1 - l;
        l = nl;
      }
      final rect = Rect.fromLTRB(
        l * frameW * s + dx,
        d.rect.top * frameH * s + dy,
        r * frameW * s + dx,
        d.rect.bottom * frameH * s + dy,
      );
      canvas.drawRect(rect, stroke);

      final tp = TextPainter(
        text: TextSpan(
          text: ' ${(d.score * 100).round()}% ',
          style: const TextStyle(
              color: Colors.white, fontSize: 11, backgroundColor: blue600),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(rect.left, math.max(0, rect.top - tp.height)));
    }
  }

  @override
  bool shouldRepaint(covariant _BoxesPainter old) => true;
}

class _StatsCard extends StatelessWidget {
  const _StatsCard({
    required this.personCount,
    required this.ms,
    required this.modelInfo,
  });

  final int personCount;
  final int ms;
  final String modelInfo;

  @override
  Widget build(BuildContext context) {
    final Color statusBg, statusFg;
    final String statusText;
    if (personCount == 0) {
      statusBg = slate700;
      statusFg = slate300;
      statusText = 'Area Kosong';
    } else if (personCount >= crowdThreshold) {
      statusBg = red500Alpha;
      statusFg = red400;
      statusText = 'Peringatan: Kepadatan Tinggi';
    } else {
      statusBg = green500Alpha;
      statusFg = green400;
      statusText = 'Subjek Terdeteksi (Normal)';
    }

    return Container(
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: slate800,
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: slate700),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Container(
            width: double.infinity,
            padding: const EdgeInsets.only(bottom: 8),
            decoration: const BoxDecoration(
              border: Border(bottom: BorderSide(color: slate700)),
            ),
            child: const Text(
              'Statistik Real-Time',
              style: TextStyle(
                  fontSize: 18,
                  fontWeight: FontWeight.bold,
                  color: Colors.white),
            ),
          ),
          const SizedBox(height: 16),
          const Text('Jumlah Subjek Terdeteksi',
              style: TextStyle(fontSize: 14, color: slate400)),
          Text(
            '$personCount',
            style: const TextStyle(
                fontSize: 36, fontWeight: FontWeight.w900, color: blue400),
          ),
          const SizedBox(height: 16),
          const Text('Status Keamanan Area',
              style: TextStyle(fontSize: 14, color: slate400)),
          const SizedBox(height: 4),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
            decoration: BoxDecoration(
              color: statusBg,
              borderRadius: BorderRadius.circular(8),
            ),
            child: Text(
              statusText,
              style: TextStyle(
                  fontSize: 12, fontWeight: FontWeight.bold, color: statusFg),
            ),
          ),
          const SizedBox(height: 16),
          Text(
            'Model: yolov8n_w8a16 · $ms ms/frame',
            style: const TextStyle(fontSize: 12, color: slate400),
          ),
          const SizedBox(height: 24),
          const Text(
            'Dikembangkan untuk Demonstrasi Pameran Pusat AI ITB.',
            style: TextStyle(fontSize: 12, color: slate500),
          ),
          if (modelInfo.isNotEmpty) ...[
            const SizedBox(height: 8),
            Text(modelInfo,
                style: const TextStyle(fontSize: 10, color: slate600)),
          ],
        ],
      ),
    );
  }
}
