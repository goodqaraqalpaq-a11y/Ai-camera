package com.personscanner.ai

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * LiteRT / TensorFlow Lite interpreter wrapper for YOLO11n / YOLOv8n models.
 * Automatically handles:
 *  - NHWC [1, 640, 640, 3] or NCHW [1, 3, 640, 640] input tensors
 *  - [1, 4+C, N] or [1, N, 4+C] output tensors (works for both 80-class COCO and 1-class custom `person`)
 *  - Letterbox preprocessing with padding
 *  - Class 0 (`person`) filtering + Non-Maximum Suppression (NMS)
 */
class YoloDetector(
    context: Context,
    modelPath: String = "model.tflite",
    numThreads: Int = 4
) {
    private val interpreter: Interpreter
    private val inputSize: Int
    private val isNchw: Boolean
    private val outDim1: Int
    private val outDim2: Int

    private val inputBuffer: ByteBuffer
    private val intValues: IntArray
    private val outputArray: Array<Array<FloatArray>>

    private val iouThreshold = 0.45f

    init {
        val options = Interpreter.Options().apply {
            setNumThreads(numThreads)
        }
        interpreter = Interpreter(loadModelFile(context, modelPath), options)

        val inputShape = interpreter.getInputTensor(0).shape()
        // NHWC: [1, H, W, 3] | NCHW: [1, 3, H, W]
        if (inputShape.size == 4 && inputShape[1] == 3) {
            isNchw = true
            inputSize = inputShape[2]
        } else {
            isNchw = false
            inputSize = inputShape[1]
        }

        val outputShape = interpreter.getOutputTensor(0).shape()
        outDim1 = outputShape[1]
        outDim2 = outputShape[2]

        inputBuffer = ByteBuffer.allocateDirect(4 * 3 * inputSize * inputSize).apply {
            order(ByteOrder.nativeOrder())
        }
        intValues = IntArray(inputSize * inputSize)
        outputArray = Array(1) { Array(outDim1) { FloatArray(outDim2) } }
    }

    private fun loadModelFile(context: Context, modelPath: String): MappedByteBuffer {
        val afd = context.assets.openFd(modelPath)
        FileInputStream(afd.fileDescriptor).use { input ->
            return input.channel.map(
                FileChannel.MapMode.READ_ONLY,
                afd.startOffset,
                afd.declaredLength
            )
        }
    }

    fun detect(sourceBitmap: Bitmap, scoreThreshold: Float): List<PersonBox> {
        val srcW = sourceBitmap.width.toFloat()
        val srcH = sourceBitmap.height.toFloat()

        // Letterbox resize preserving aspect ratio
        val scale = min(inputSize / srcW, inputSize / srcH)
        val scaledW = (srcW * scale).toInt()
        val scaledH = (srcH * scale).toInt()
        val padX = (inputSize - scaledW) / 2f
        val padY = (inputSize - scaledH) / 2f

        val letterbox = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(letterbox)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val resized = Bitmap.createScaledBitmap(sourceBitmap, scaledW, scaledH, true)
        canvas.drawBitmap(resized, padX, padY, null)

        fillInputBuffer(letterbox)

        if (resized !== sourceBitmap) resized.recycle()
        letterbox.recycle()

        interpreter.run(inputBuffer, outputArray)

        val candidates = mutableListOf<PersonBox>()
        val raw = outputArray[0]

        // Ultralytics default: [1, 84, 8400] (channelsFirst = true)
        // Transposed format:   [1, 8400, 84] (channelsFirst = false)
        val channelsFirst = outDim1 < outDim2
        val numBoxes = if (channelsFirst) outDim2 else outDim1
        val numAttrs = if (channelsFirst) outDim1 else outDim2

        // Class index 4 = class 0 (`person`) in both 80-class COCO [cx,cy,w,h,p0..p79]
        // and 1-class custom model [cx,cy,w,h,p0]
        if (numAttrs < 5) return emptyList()

        for (i in 0 until numBoxes) {
            val score = if (channelsFirst) raw[4][i] else raw[i][4]
            if (score < scoreThreshold) continue

            var cx = if (channelsFirst) raw[0][i] else raw[i][0]
            var cy = if (channelsFirst) raw[1][i] else raw[i][1]
            var w = if (channelsFirst) raw[2][i] else raw[i][2]
            var h = if (channelsFirst) raw[3][i] else raw[i][3]

            // Handle normalized [0..1] coordinates from some TFLite exports
            if (w <= 2f && h <= 2f) {
                cx *= inputSize
                cy *= inputSize
                w *= inputSize
                h *= inputSize
            }

            // Undo letterbox padding and scale back to source bitmap pixels
            val left = ((cx - w / 2f) - padX) / scale
            val top = ((cy - h / 2f) - padY) / scale
            val right = ((cx + w / 2f) - padX) / scale
            val bottom = ((cy + h / 2f) - padY) / scale

            val clamped = RectF(
                left.coerceIn(0f, srcW),
                top.coerceIn(0f, srcH),
                right.coerceIn(0f, srcW),
                bottom.coerceIn(0f, srcH)
            )
            if (clamped.width() > 4f && clamped.height() > 4f) {
                candidates.add(PersonBox(clamped, score))
            }
        }

        return applyNms(candidates, iouThreshold)
    }

    private fun fillInputBuffer(bitmap: Bitmap) {
        inputBuffer.rewind()
        bitmap.getPixels(intValues, 0, inputSize, 0, 0, inputSize, inputSize)

        if (!isNchw) {
            // NHWC: RGB RGB RGB ...
            for (pixel in intValues) {
                inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
                inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
                inputBuffer.putFloat((pixel and 0xFF) / 255f)
            }
        } else {
            // NCHW: RRR... GGG... BBB...
            val size = intValues.size
            for (i in 0 until size) {
                inputBuffer.putFloat(((intValues[i] shr 16) and 0xFF) / 255f)
            }
            for (i in 0 until size) {
                inputBuffer.putFloat(((intValues[i] shr 8) and 0xFF) / 255f)
            }
            for (i in 0 until size) {
                inputBuffer.putFloat((intValues[i] and 0xFF) / 255f)
            }
        }
    }

    private fun applyNms(boxes: List<PersonBox>, iouThreshold: Float): List<PersonBox> {
        val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
        val selected = mutableListOf<PersonBox>()

        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            selected.add(best)
            sorted.removeAll { other -> computeIou(best.rect, other.rect) > iouThreshold }
        }
        return selected
    }

    private fun computeIou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)

        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = a.width() * a.height()
        val areaB = b.width() * b.height()
        return interArea / (areaA + areaB - interArea)
    }

    fun close() {
        interpreter.close()
    }
}
