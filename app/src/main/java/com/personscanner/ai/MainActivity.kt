package com.personscanner.ai

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: OverlayView
    private lateinit var countText: TextView
    private lateinit var statusDot: View
    private lateinit var thresholdLabel: TextView
    private lateinit var latencyLabel: TextView
    private lateinit var permissionContainer: LinearLayout
    private lateinit var nightModeBtn: Button
    private lateinit var zoomBtn: Button
    private lateinit var alertBtn: Button

    private lateinit var cameraExecutor: ExecutorService
    private var yoloDetector: YoloDetector? = null
    private var camera: Camera? = null

    private var lensFacing = CameraSelector.LENS_FACING_BACK
    @Volatile private var scoreThreshold = 0.35f
    @Volatile private var nightModeEnabled = false
    @Volatile private var zoom2xEnabled = false
    @Volatile private var alertEnabled = true

    private val isProcessing = AtomicBoolean(false)
    private var lastPersonCount = 0
    private var lastAlertTime = 0L

    private val nightPaint = Paint().apply {
        // Boost brightness and contrast for dark/shadowed areas
        val contrast = 1.45f
        val brightness = 38f
        val cm = ColorMatrix(
            floatArrayOf(
                contrast, 0f, 0f, 0f, brightness,
                0f, contrast, 0f, 0f, brightness,
                0f, 0f, contrast, 0f, brightness,
                0f, 0f, 0f, 1f, 0f
            )
        )
        colorFilter = ColorMatrixColorFilter(cm)
    }

    private val requestPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { isGranted ->
            if (isGranted) {
                permissionContainer.visibility = View.GONE
                startCamera()
            } else {
                permissionContainer.visibility = View.VISIBLE
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        countText = findViewById(R.id.countText)
        statusDot = findViewById(R.id.statusDot)
        thresholdLabel = findViewById(R.id.thresholdLabel)
        latencyLabel = findViewById(R.id.latencyLabel)
        permissionContainer = findViewById(R.id.permissionContainer)
        nightModeBtn = findViewById(R.id.nightModeBtn)
        zoomBtn = findViewById(R.id.zoomBtn)
        alertBtn = findViewById(R.id.alertBtn)

        val switchBtn: Button = findViewById(R.id.switchCameraBtn)
        val grantBtn: Button = findViewById(R.id.grantPermissionBtn)
        val seekBar: SeekBar = findViewById(R.id.thresholdSeekBar)

        cameraExecutor = Executors.newSingleThreadExecutor()

        switchBtn.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                CameraSelector.LENS_FACING_FRONT
            } else {
                CameraSelector.LENS_FACING_BACK
            }
            overlayView.clear()
            startCamera()
        }

        nightModeBtn.setOnClickListener {
            nightModeEnabled = !nightModeEnabled
            updateToggleStyle(
                nightModeBtn,
                nightModeEnabled,
                if (nightModeEnabled) "Ночь: ВКЛ" else "Ночь: ВЫКЛ"
            )
        }

        zoomBtn.setOnClickListener {
            zoom2xEnabled = !zoom2xEnabled
            updateToggleStyle(
                zoomBtn,
                zoom2xEnabled,
                if (zoom2xEnabled) "Зум: 2x" else "Зум: 1x"
            )
            camera?.cameraControl?.setZoomRatio(if (zoom2xEnabled) 2.0f else 1.0f)
        }

        alertBtn.setOnClickListener {
            alertEnabled = !alertEnabled
            updateToggleStyle(
                alertBtn,
                alertEnabled,
                if (alertEnabled) "Сигнал: ВКЛ" else "Сигнал: ВЫКЛ"
            )
        }

        grantBtn.setOnClickListener {
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        // Confidence range: 20% .. 90%
        seekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                val percent = 20 + progress
                thresholdLabel.text = "Точность ИИ: $percent%"
                scoreThreshold = percent / 100f
            }

            override fun onStartTrackingTouch(sb: SeekBar?) {}
            override fun onStopTrackingTouch(sb: SeekBar?) {}
        })

        initDetector()
        checkCameraPermission()
    }

    private fun updateToggleStyle(btn: Button, active: Boolean, label: String) {
        btn.text = label
        if (active) {
            btn.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#00E5A3"))
            btn.setTextColor(Color.parseColor("#0A1210"))
        } else {
            btn.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#1E293B"))
            btn.setTextColor(Color.parseColor("#E2F1EC"))
        }
    }

    private fun initDetector() {
        cameraExecutor.execute {
            try {
                yoloDetector?.close()
                yoloDetector = YoloDetector(this, "model.tflite", numThreads = 4)
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(
                        this,
                        "Ошибка загрузки model.tflite: ${e.message}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    private fun checkCameraPermission() {
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        if (granted) {
            permissionContainer.visibility = View.GONE
            startCamera()
        } else {
            permissionContainer.visibility = View.VISIBLE
            requestPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                processFrame(imageProxy)
            }

            val selector = CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(this, selector, preview, imageAnalysis)
                camera?.cameraControl?.setZoomRatio(if (zoom2xEnabled) 2.0f else 1.0f)
            } catch (e: Exception) {
                Toast.makeText(this, "Ошибка камеры: ${e.message}", Toast.LENGTH_SHORT).show()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(imageProxy: ImageProxy) {
        val detector = yoloDetector
        if (detector == null || !isProcessing.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        val startTime = SystemClock.uptimeMillis()
        try {
            val buffer = imageProxy.planes[0].buffer
            buffer.rewind()
            val rawBitmap = Bitmap.createBitmap(
                imageProxy.width,
                imageProxy.height,
                Bitmap.Config.ARGB_8888
            )
            rawBitmap.copyPixelsFromBuffer(buffer)

            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (lensFacing == CameraSelector.LENS_FACING_FRONT) {
                    postScale(-1f, 1f)
                }
            }

            var frame = Bitmap.createBitmap(
                rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, matrix, true
            )
            if (frame !== rawBitmap) rawBitmap.recycle()

            if (nightModeEnabled) {
                val enhanced = Bitmap.createBitmap(frame.width, frame.height, Bitmap.Config.ARGB_8888)
                Canvas(enhanced).drawBitmap(frame, 0f, 0f, nightPaint)
                frame.recycle()
                frame = enhanced
            }

            val frameW = frame.width
            val frameH = frame.height
            val boxes = detector.detect(frame, scoreThreshold)
            frame.recycle()

            val latency = SystemClock.uptimeMillis() - startTime

            runOnUiThread {
                countText.text = "Людей в кадре: ${boxes.size}"
                statusDot.setBackgroundResource(
                    if (boxes.isNotEmpty()) R.drawable.dot_active else R.drawable.dot_idle
                )
                latencyLabel.text = "$latency мс"
                overlayView.setResults(boxes, frameW, frameH)

                if (alertEnabled && boxes.size > lastPersonCount) {
                    triggerAlertVibration()
                }
                lastPersonCount = boxes.size
            }
        } catch (_: Exception) {
            // Skip frame if camera rotated mid-analysis
        } finally {
            isProcessing.set(false)
            imageProxy.close()
        }
    }

    private fun triggerAlertVibration() {
        val now = SystemClock.uptimeMillis()
        if (now - lastAlertTime < 1200L) return
        lastAlertTime = now

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vm.defaultVibrator.vibrate(
                VibrationEffect.createOneShot(120, VibrationEffect.DEFAULT_AMPLITUDE)
            )
        } else {
            @Suppress("DEPRECATION")
            val v = getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                v.vibrate(VibrationEffect.createOneShot(120, VibrationEffect.DEFAULT_AMPLITUDE))
            } else {
                @Suppress("DEPRECATION")
                v.vibrate(120)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cameraExecutor.shutdown()
        yoloDetector?.close()
    }
}
