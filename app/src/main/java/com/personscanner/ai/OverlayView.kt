package com.personscanner.ai

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.max
import kotlin.math.min

data class PersonBox(
    val rect: RectF, // coordinates in source image pixels
    val confidence: Float
)

class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private var boxes: List<PersonBox> = emptyList()
    private var imageWidth: Int = 1
    private var imageHeight: Int = 1

    private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(38, 0, 229, 163)
        style = Paint.Style.FILL
    }

    private val boxStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 229, 163)
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }

    private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(120, 255, 214)
        style = Paint.Style.STROKE
        strokeWidth = 10f
        strokeCap = Paint.Cap.ROUND
    }

    private val labelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 229, 163)
        style = Paint.Style.FILL
    }

    private val labelTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(10, 18, 16)
        textSize = 36f
        isFakeBoldText = true
    }

    fun setResults(results: List<PersonBox>, srcWidth: Int, srcHeight: Int) {
        boxes = results
        imageWidth = max(1, srcWidth)
        imageHeight = max(1, srcHeight)
        invalidate()
    }

    fun clear() {
        boxes = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (boxes.isEmpty()) return

        // Match CameraX PreviewView ScaleType.FILL_CENTER
        val scale = max(width.toFloat() / imageWidth, height.toFloat() / imageHeight)
        val offsetX = (width - imageWidth * scale) / 2f
        val offsetY = (height - imageHeight * scale) / 2f

        for (person in boxes) {
            val left = person.rect.left * scale + offsetX
            val top = person.rect.top * scale + offsetY
            val right = person.rect.right * scale + offsetX
            val bottom = person.rect.bottom * scale + offsetY

            val mapped = RectF(left, top, right, bottom)
            canvas.drawRoundRect(mapped, 14f, 14f, boxFillPaint)
            canvas.drawRoundRect(mapped, 14f, 14f, boxStrokePaint)

            val cornerLen = min(mapped.width(), mapped.height()) * 0.22f
            canvas.drawLine(left, top, left + cornerLen, top, cornerPaint)
            canvas.drawLine(left, top, left, top + cornerLen, cornerPaint)

            canvas.drawLine(right, top, right - cornerLen, top, cornerPaint)
            canvas.drawLine(right, top, right, top + cornerLen, cornerPaint)

            canvas.drawLine(left, bottom, left + cornerLen, bottom, cornerPaint)
            canvas.drawLine(left, bottom, left, bottom - cornerLen, cornerPaint)

            canvas.drawLine(right, bottom, right - cornerLen, bottom, cornerPaint)
            canvas.drawLine(right, bottom, right, bottom - cornerLen, cornerPaint)

            val percent = (person.confidence * 100).toInt()
            val label = "Человек $percent%"
            val textWidth = labelTextPaint.measureText(label)
            val padX = 16f
            val padY = 10f
            val labelHeight = 46f

            val labelTop = if (top - labelHeight - 8f > 0f) top - labelHeight - 8f else top + 8f
            val bgRect = RectF(left, labelTop, left + textWidth + padX * 2, labelTop + labelHeight)
            canvas.drawRoundRect(bgRect, 10f, 10f, labelBgPaint)
            canvas.drawText(label, left + padX, labelTop + labelHeight - padY, labelTextPaint)
        }
    }
}
