package com.example.detectionapp

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import android.graphics.Rect
import android.util.Log

class FaceOverlayView(context: Context, attrs: AttributeSet?) : View(context, attrs) {

    private var faceRect: Rect? = null
    private val paint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }

    fun setFaceRect(rect: Rect?) {
        faceRect = rect
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        faceRect?.let {
            Log.d("DRAW", "drawing rect=$it view=$width x $height")

            val scaleX = width.toFloat() / 480f
            val scaleY = height.toFloat() / 640f

            val mapped = Rect(
                (it.left * scaleX).toInt(),
                (it.top * scaleY).toInt(),
                (it.right * scaleX).toInt(),
                (it.bottom * scaleY).toInt()
            )

            canvas.drawRect(mapped, paint)
        }
    }
}