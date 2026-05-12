import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() {
  runApp(const ArabicDigitApp());
}

class ArabicDigitApp extends StatelessWidget {
  const ArabicDigitApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Arabic Digit Recognition',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(useMaterial3: true),
      home: const HomePage(),
    );
  }
}

class PreprocessResult {
  final List<List<List<List<double>>>> input;
  final Uint8List previewBytes;

  PreprocessResult(this.input, this.previewBytes);
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final ImagePicker picker = ImagePicker();

  Interpreter? interpreter;
  String? selectedImagePath;
  Uint8List? processedPreview;

  int? predictedDigit;
  double confidence = 0.0;
  List<double> probabilities = List.filled(10, 0.0);

  @override
  void initState() {
    super.initState();
    loadModel();
  }

  Future<void> loadModel() async {
    interpreter = await Interpreter.fromAsset(
      'assets/models/arabic_digit_model.tflite',
    );
    setState(() {});
  }

  Future<void> takePhoto() async {
    final XFile? image = await picker.pickImage(
      source: ImageSource.camera,
      imageQuality: 100,
    );

    if (image == null) return;

    setState(() {
      selectedImagePath = image.path;
      predictedDigit = null;
      processedPreview = null;
    });

    await predictImage(image.path);
  }

  Future<void> pickFromGallery() async {
    final XFile? image = await picker.pickImage(
      source: ImageSource.gallery,
      imageQuality: 100,
    );

    if (image == null) return;

    setState(() {
      selectedImagePath = image.path;
      predictedDigit = null;
      processedPreview = null;
    });

    await predictImage(image.path);
  }

  Future<void> predictImage(String path) async {
    if (interpreter == null) return;

    final result = preprocessImage(path);

    final output = List.generate(
      1,
      (_) => List.filled(10, 0.0),
    );

    interpreter!.run(result.input, output);

    final probs = output[0];

    int maxIndex = 0;
    double maxValue = probs[0];

    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > maxValue) {
        maxValue = probs[i];
        maxIndex = i;
      }
    }

    setState(() {
      predictedDigit = maxIndex;
      confidence = maxValue;
      probabilities = probs;
      processedPreview = result.previewBytes;
    });
  }

  PreprocessResult preprocessImage(String path) {
    final bytes = File(path).readAsBytesSync();
    final original = img.decodeImage(bytes);

    if (original == null) {
      throw Exception('Could not decode image');
    }

    final resizedOriginal = img.copyResize(
      original,
      width: 700,
      interpolation: img.Interpolation.linear,
    );

    final gray = img.grayscale(resizedOriginal);
    final threshold = otsuThreshold(gray);

    final binary = img.Image(width: gray.width, height: gray.height);

    for (int y = 0; y < gray.height; y++) {
      for (int x = 0; x < gray.width; x++) {
        final value = gray.getPixel(x, y).r.toInt();

        if (value < threshold) {
          binary.setPixelRgb(x, y, 255, 255, 255);
        } else {
          binary.setPixelRgb(x, y, 0, 0, 0);
        }
      }
    }

    final component = findLargestComponent(binary);

    if (component == null) {
      throw Exception('No digit found');
    }

    final minX = component['minX']!;
    final minY = component['minY']!;
    final maxX = component['maxX']!;
    final maxY = component['maxY']!;

    final boxW = maxX - minX + 1;
    final boxH = maxY - minY + 1;

    final margin = (0.35 * (boxW > boxH ? boxW : boxH)).toInt();

    final x1 = (minX - margin).clamp(0, binary.width - 1);
    final y1 = (minY - margin).clamp(0, binary.height - 1);
    final x2 = (maxX + margin).clamp(0, binary.width - 1);
    final y2 = (maxY + margin).clamp(0, binary.height - 1);

    final crop = img.copyCrop(
      binary,
      x: x1,
      y: y1,
      width: x2 - x1 + 1,
      height: y2 - y1 + 1,
    );

    final tightCrop = tightCropDigit(crop);

    final side =
        tightCrop.width > tightCrop.height ? tightCrop.width : tightCrop.height;

    final square = img.Image(width: side, height: side);
    img.fill(square, color: img.ColorRgb8(0, 0, 0));

    final offsetX = ((side - tightCrop.width) / 2).round();
    final offsetY = ((side - tightCrop.height) / 2).round();

    img.compositeImage(
      square,
      tightCrop,
      dstX: offsetX,
      dstY: offsetY,
    );

    final digit20 = img.copyResize(
      square,
      width: 20,
      height: 20,
      interpolation: img.Interpolation.linear,
    );

    final final28 = img.Image(width: 28, height: 28);
    img.fill(final28, color: img.ColorRgb8(0, 0, 0));

    img.compositeImage(
      final28,
      digit20,
      dstX: 4,
      dstY: 4,
    );

    final input = List.generate(
      1,
      (_) => List.generate(
        28,
        (_) => List.generate(
          28,
          (_) => List.filled(1, 0.0),
        ),
      ),
    );

    for (int y = 0; y < 28; y++) {
      for (int x = 0; x < 28; x++) {
        final pixel = final28.getPixel(x, y);
        final value = pixel.r.toDouble() / 255.0;

        input[0][y][x][0] = value;
      }
    }

    final preview = img.encodePng(
      img.copyResize(
        final28,
        width: 280,
        height: 280,
        interpolation: img.Interpolation.nearest,
      ),
    );

    return PreprocessResult(input, Uint8List.fromList(preview));
  }

  Map<String, int>? findLargestComponent(img.Image binary) {
    final width = binary.width;
    final height = binary.height;

    final visited = List.generate(
      height,
      (_) => List.filled(width, false),
    );

    Map<String, int>? bestComponent;
    int bestArea = 0;

    final directions = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [1, 1],
      [-1, -1],
      [1, -1],
      [-1, 1],
    ];

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        if (visited[y][x]) continue;

        final value = binary.getPixel(x, y).r.toInt();

        if (value < 128) {
          visited[y][x] = true;
          continue;
        }

        final queue = <List<int>>[];
        queue.add([x, y]);
        visited[y][x] = true;

        int minX = x;
        int minY = y;
        int maxX = x;
        int maxY = y;
        int area = 0;

        while (queue.isNotEmpty) {
          final point = queue.removeLast();
          final px = point[0];
          final py = point[1];

          area++;

          if (px < minX) minX = px;
          if (py < minY) minY = py;
          if (px > maxX) maxX = px;
          if (py > maxY) maxY = py;

          for (final d in directions) {
            final nx = px + d[0];
            final ny = py + d[1];

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
            if (visited[ny][nx]) continue;

            final nValue = binary.getPixel(nx, ny).r.toInt();

            visited[ny][nx] = true;

            if (nValue > 128) {
              queue.add([nx, ny]);
            }
          }
        }

        final boxW = maxX - minX + 1;
        final boxH = maxY - minY + 1;

        if (area < 25) continue;
        if (boxW < 8 || boxH < 8) continue;
        if (boxW > width * 0.65) continue;
        if (boxH > height * 0.65) continue;

        final aspectRatio = boxW / boxH;
        if (aspectRatio < 0.08 || aspectRatio > 6.0) continue;

        if (area > bestArea) {
          bestArea = area;
          bestComponent = {
            'minX': minX,
            'minY': minY,
            'maxX': maxX,
            'maxY': maxY,
            'area': area,
          };
        }
      }
    }

    return bestComponent;
  }

  img.Image tightCropDigit(img.Image source) {
    int minX = source.width;
    int minY = source.height;
    int maxX = 0;
    int maxY = 0;

    for (int y = 0; y < source.height; y++) {
      for (int x = 0; x < source.width; x++) {
        final value = source.getPixel(x, y).r.toInt();

        if (value > 128) {
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX <= minX || maxY <= minY) {
      return source;
    }

    return img.copyCrop(
      source,
      x: minX,
      y: minY,
      width: maxX - minX + 1,
      height: maxY - minY + 1,
    );
  }

  int otsuThreshold(img.Image gray) {
    final histogram = List<int>.filled(256, 0);

    for (int y = 0; y < gray.height; y++) {
      for (int x = 0; x < gray.width; x++) {
        final value = gray.getPixel(x, y).r.toInt();
        histogram[value]++;
      }
    }

    final total = gray.width * gray.height;
    double sum = 0;

    for (int i = 0; i < 256; i++) {
      sum += i * histogram[i];
    }

    double sumB = 0;
    int wB = 0;
    int wF = 0;

    double maxVariance = 0;
    int threshold = 128;

    for (int i = 0; i < 256; i++) {
      wB += histogram[i];

      if (wB == 0) continue;

      wF = total - wB;
      if (wF == 0) break;

      sumB += i * histogram[i];

      final mB = sumB / wB;
      final mF = (sum - sumB) / wF;

      final variance = wB * wF * (mB - mF) * (mB - mF);

      if (variance > maxVariance) {
        maxVariance = variance;
        threshold = i;
      }
    }

    return threshold;
  }

  @override
  void dispose() {
    interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final modelLoaded = interpreter != null;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Arabic Digit Recognition'),
      ),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Text(
              modelLoaded ? 'Model loaded successfully' : 'Loading model...',
              style: const TextStyle(fontWeight: FontWeight.bold),
            ),
            const SizedBox(height: 12),
            if (selectedImagePath != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(
                  File(selectedImagePath!),
                  height: 220,
                  fit: BoxFit.contain,
                ),
              )
            else
              Container(
                height: 220,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  border: Border.all(color: Colors.grey),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: const Text('No image selected'),
              ),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                ElevatedButton(
                  onPressed: modelLoaded ? takePhoto : null,
                  child: const Text('Open Camera'),
                ),
                const SizedBox(width: 12),
                OutlinedButton(
                  onPressed: modelLoaded ? pickFromGallery : null,
                  child: const Text('Gallery'),
                ),
              ],
            ),
            const SizedBox(height: 16),
            if (processedPreview != null) ...[
              const Text(
                'Processed 28×28 Input',
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: 8),
              Image.memory(
                processedPreview!,
                height: 140,
                width: 140,
                fit: BoxFit.contain,
              ),
              const SizedBox(height: 16),
            ],
            if (predictedDigit != null) ...[
              Text(
                'Predicted Digit: $predictedDigit',
                style: const TextStyle(
                  fontSize: 28,
                  fontWeight: FontWeight.bold,
                ),
              ),
              Text(
                'Confidence: ${(confidence * 100).toStringAsFixed(2)}%',
                style: const TextStyle(fontSize: 18),
              ),
              const SizedBox(height: 16),
              ...List.generate(10, (index) {
                final value = probabilities[index];

                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Row(
                    children: [
                      SizedBox(
                        width: 60,
                        child: Text('Digit $index'),
                      ),
                      Expanded(
                        child: LinearProgressIndicator(value: value),
                      ),
                      const SizedBox(width: 8),
                      Text('${(value * 100).toStringAsFixed(1)}%'),
                    ],
                  ),
                );
              }),
            ],
          ],
        ),
      ),
    );
  }
}