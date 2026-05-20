package com.example.detectionapp

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Rect
import android.os.Bundle
import android.util.Log
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: FaceOverlayView
    private lateinit var resultText: TextView

    private lateinit var drowsyModel: Interpreter
    private lateinit var ferModel: Interpreter

    private val emotions = arrayOf(
        "Angry",
        "Disgust",
        "Fear",
        "Happy",
        "Sad",
        "Surprise",
        "Neutral"
    )

    private val DROWSY_THRESHOLD = 0.5f

    private var lastFrameTime = 0L
    private val FRAME_INTERVAL = 200L // 5 FPS


    private val cameraExecutor = Executors.newSingleThreadExecutor()

    private val faceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .build()

        FaceDetection.getClient(options)
    }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else Toast.makeText(this, "Camera permission denied", Toast.LENGTH_SHORT).show()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        drowsyModel = Interpreter(loadModelFile("Drowsy.tflite"))
        ferModel = Interpreter(loadModelFile("FER.tflite"))

        previewView = findViewById(R.id.previewView)
        resultText = findViewById(R.id.resultText)
        overlayView = findViewById(R.id.overlay)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun loadModelFile(name: String): MappedByteBuffer {

        val fileDescriptor = assets.openFd(name)
        val inputStream = fileDescriptor.createInputStream()
        val fileChannel = inputStream.channel

        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.declaredLength
        )
    }

    private fun startCamera() {

        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({

            val cameraProvider = cameraProviderFuture.get()
            val rotation = previewView.display.rotation

            val preview = Preview.Builder()
                .setTargetRotation(rotation)
                .build()
                .also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setTargetRotation(rotation)
                .build()

            imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                processFrame(imageProxy)
            }

            cameraProvider.unbindAll()

            cameraProvider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_FRONT_CAMERA,
                preview,
                imageAnalysis
            )

        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(imageProxy: ImageProxy) {

        val now = System.currentTimeMillis()
        if (now - lastFrameTime < FRAME_INTERVAL) {
            imageProxy.close()
            return
        }
        lastFrameTime = now

        val mediaImage = imageProxy.image ?: run {
            imageProxy.close()
            return
        }

        val inputImage = InputImage.fromMediaImage(
            mediaImage,
            imageProxy.imageInfo.rotationDegrees
        )

        faceDetector.process(inputImage)
            .addOnSuccessListener { faces ->

                if (faces.isEmpty()) {
                    runOnUiThread {
                        overlayView.setFaceRect(null)
                    }
                    imageProxy.close()
                    return@addOnSuccessListener
                }

                val face = faces[0]
                val box = face.boundingBox

                // 1. рисуем рамку
                runOnUiThread {
                    overlayView.setFaceRect(box)
                }

                // 2. конвертируем ImageProxy → Bitmap
                val bitmap = imageProxyToBitmap(imageProxy)

                // 3. нормализуем bounding box
                val safeBox = Rect(
                    box.left.coerceIn(0, bitmap.width - 1),
                    box.top.coerceIn(0, bitmap.height - 1),
                    box.right.coerceIn(1, bitmap.width),
                    box.bottom.coerceIn(1, bitmap.height)
                )

                if (safeBox.width() <= 0 || safeBox.height() <= 0) {
                    imageProxy.close()
                    return@addOnSuccessListener
                }

                // 4. crop лица
                val faceBitmap = Bitmap.createBitmap(
                    bitmap,
                    safeBox.left,
                    safeBox.top,
                    safeBox.width(),
                    safeBox.height()
                )

                // 5. resize под модели 48x48
                val resized = Bitmap.createScaledBitmap(faceBitmap, 48, 48, true)

                // 6. grayscale float input
                val input = bitmapToGray(resized)

                // 7. инференс двух моделей
                val drowsyScore = runDrowsyModel(input)
                val ferResult = runFerModel(input)

                // 8. UI вывод (интерпретированный)
                runOnUiThread {

                    val maxIndex = ferResult.indices.maxByOrNull { ferResult[it] } ?: -1
                    val emotion = if (maxIndex >= 0) emotions[maxIndex] else "Unknown"

                    val drowsyLabel =
                        if (drowsyScore >= DROWSY_THRESHOLD) "DROWSY"
                        else "AWAKE"

                    resultText.text =
                        "Driver state: $drowsyLabel\nEmotion: $emotion"
                }

                imageProxy.close()
            }
            .addOnFailureListener {
                imageProxy.close()
            }
    }

    private fun imageProxyToBitmap(image: ImageProxy): Bitmap {

        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val nv21 = ByteArray(ySize + uSize + vSize)

        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        val yuvImage = android.graphics.YuvImage(
            nv21,
            android.graphics.ImageFormat.NV21,
            image.width,
            image.height,
            null
        )

        val out = java.io.ByteArrayOutputStream()

        yuvImage.compressToJpeg(
            android.graphics.Rect(0, 0, image.width, image.height),
            100,
            out
        )

        val bytes = out.toByteArray()

        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun drawBox(bitmap: Bitmap, rect: Rect): Bitmap {
        val mutable = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = android.graphics.Canvas(mutable)

        val paint = android.graphics.Paint().apply {
            color = android.graphics.Color.RED
            style = android.graphics.Paint.Style.STROKE
            strokeWidth = 6f
        }

        canvas.drawRect(rect, paint)
        return mutable
    }

    private fun bitmapToGray(bitmap: Bitmap): FloatArray {

        val w = bitmap.width
        val h = bitmap.height

        val out = FloatArray(w * h)

        var i = 0

        for (y in 0 until h) {
            for (x in 0 until w) {

                val p = bitmap.getPixel(x, y)

                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF

                out[i++] = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
            }
        }

        return out
    }

    private fun toInputBuffer(input: FloatArray): ByteBuffer {

        val buffer = ByteBuffer.allocateDirect(4 * 48 * 48)
        buffer.order(ByteOrder.nativeOrder())

        for (v in input) {
            buffer.putFloat(v)
        }

        buffer.rewind()
        return buffer
    }

    private fun runFerModel(input: FloatArray): FloatArray {

        val inputBuffer = toInputBuffer(input)

        val output = Array(1) { FloatArray(7) }

        ferModel.run(inputBuffer, output)

        return output[0]
    }

    private fun runDrowsyModel(input: FloatArray): Float {

        val inputBuffer = toInputBuffer(input)

        val output = Array(1) { FloatArray(1) }

        drowsyModel.run(inputBuffer, output)

        return output[0][0]
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        faceDetector.close()
        drowsyModel.close()
        ferModel.close()
    }
}