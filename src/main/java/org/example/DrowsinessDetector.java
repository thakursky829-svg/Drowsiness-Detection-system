package org.example;

import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.opencv.opencv_face.*;
import org.bytedeco.opencv.opencv_objdetect.*;
import org.bytedeco.opencv.opencv_videoio.*;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.global.opencv_highgui;
import org.bytedeco.opencv.global.opencv_face;

import javax.sound.sampled.*;
import java.io.File;

public class DrowsinessDetector {

    // Adjust these two variables to match your camera and eye shape
    private static final double EAR_THRESHOLD = 0.25;
    private static final int FRAME_CHECK = 10;
    private static final int OPEN_FRAMES_TO_RESET = 3;
    private static Clip alarmClip;
    private static boolean alarmOn = false;

    public static void main(String[] args) {
        // 1. Load Audio
        loadAudio("alarm.wav");

        // 2. Load OpenCV Models
        CascadeClassifier faceDetector = new CascadeClassifier("haarcascade_frontalface_alt2.xml");
        Facemark facemark = FacemarkLBF.create();
        facemark.loadModel("lbfmodel.yaml");

        // 3. Initialize Webcam
        VideoCapture cap = new VideoCapture(0);
        if (!cap.isOpened()) {
            System.out.println("Error: Cannot open webcam.");
            return;
        }

        Mat frame = new Mat();
        Mat gray = new Mat();
        int flag = 0;
        int openFrames = 0;

        System.out.println("Starting drowsiness detection... Press 'q' in the window to quit");

        try {
        while (true) {
            cap.read(frame);
            if (frame.empty()) break;

            // Resize and convert to grayscale
            opencv_imgproc.resize(frame, frame, new Size(600, 450));
            opencv_imgproc.cvtColor(frame, gray, opencv_imgproc.COLOR_BGR2GRAY);
            opencv_imgproc.equalizeHist(gray, gray);

            // Detect faces
            RectVector faces = new RectVector();
            faceDetector.detectMultiScale(gray, faces);

            boolean eyesMeasured = false;
            if (faces.size() > 0) {
                Point2fVectorVector landmarks = new Point2fVectorVector();
                boolean success = facemark.fit(gray, faces, landmarks);

                if (success) {
                    for (long i = 0; i < landmarks.size(); i++) {
                        Point2fVector shape = landmarks.get(i);

                        // Extract eye coordinates (68-point model indices)
                        // Left eye: 36 to 41, Right eye: 42 to 47
                        Point2f[] leftEye = extractEye(shape, 36, 41);
                        Point2f[] rightEye = extractEye(shape, 42, 47);

                        double leftEAR = eyeAspectRatio(leftEye);
                        double rightEAR = eyeAspectRatio(rightEye);
                        double ear = (leftEAR + rightEAR) / 2.0;
                        eyesMeasured = true;

                        // Draw contours around eyes
                        drawEye(frame, leftEye);
                        drawEye(frame, rightEye);

                        // Drowsiness logic
                        if (ear < EAR_THRESHOLD) {
                            openFrames = 0;
                            flag++;
                            System.out.println("Eyes closed count: " + flag);

                            if (flag >= FRAME_CHECK) {
                                opencv_imgproc.putText(frame, "****************ALERT!****************",
                                        new Point(10, 30), opencv_imgproc.FONT_HERSHEY_SIMPLEX, 0.7,
                                        new Scalar(0, 0, 255, 0), 2, opencv_imgproc.LINE_AA, false);

                                if (!alarmOn) {
                                    playAlarm();
                                    alarmOn = alarmClip != null && alarmClip.isRunning();
                                }
                            }
                        }
                        // Reset outside this block so missed face/landmark frames
                        // cannot leave a previously started alarm running.
                        if (ear >= EAR_THRESHOLD) {
                            openFrames++;
                            if (openFrames >= OPEN_FRAMES_TO_RESET) {
                                flag = 0;
                                stopAlarm();
                                alarmOn = false;
                            }
                        }
                    }
                }
            }

            if (!eyesMeasured) {
                openFrames++;
                if (openFrames >= OPEN_FRAMES_TO_RESET) {
                    flag = 0;
                    stopAlarm();
                    alarmOn = false;
                }
            }

            opencv_highgui.imshow("Drowsiness Detection", frame);
            int key = opencv_highgui.waitKey(1) & 0xFF;
            if (key == 'q' || key == 'Q') {
                break;
            }
        }
        } finally {
            stopAlarm();
            if (alarmClip != null) {
                alarmClip.close();
                alarmClip = null;
            }
            cap.release();
            opencv_highgui.destroyAllWindows();
        }
    }

    // --- Helper Methods ---

    private static double eyeAspectRatio(Point2f[] eye) {
        double A = distance(eye[1], eye[5]);
        double B = distance(eye[2], eye[4]);
        double C = distance(eye[0], eye[3]);
        return (A + B) / (2.0 * C);
    }

    private static double distance(Point2f p1, Point2f p2) {
        return Math.sqrt(Math.pow(p1.x() - p2.x(), 2) + Math.pow(p1.y() - p2.y(), 2));
    }

    private static Point2f[] extractEye(Point2fVector shape, int startIdx, int endIdx) {
        int size = endIdx - startIdx + 1;
        Point2f[] eye = new Point2f[size];
        for (int i = 0; i < size; i++) {
            eye[i] = new Point2f(shape.get(startIdx + i).x(), shape.get(startIdx + i).y());
        }
        return eye;
    }

    private static void drawEye(Mat frame, Point2f[] eye) {
        for (int i = 0; i < eye.length; i++) {
            Point p1 = new Point((int) eye[i].x(), (int) eye[i].y());
            Point p2 = new Point((int) eye[(i + 1) % eye.length].x(), (int) eye[(i + 1) % eye.length].y());
            opencv_imgproc.line(frame, p1, p2, new Scalar(0, 255, 0, 0), 1, opencv_imgproc.LINE_AA, 0);
        }
    }

    private static void loadAudio(String filePath) {
        try {
            File audioFile = new File(filePath);
            AudioInputStream audioStream = AudioSystem.getAudioInputStream(audioFile);
            alarmClip = AudioSystem.getClip();
            alarmClip.open(audioStream);
        } catch (Exception e) {
            System.out.println("Warning: Could not load " + filePath + "; alarm sound is unavailable: " + e.getMessage());
        }
    }

    private static void playAlarm() {
        if (alarmClip != null) {
            alarmClip.setFramePosition(0);
            alarmClip.loop(Clip.LOOP_CONTINUOUSLY);
        }
    }

    private static void stopAlarm() {
        if (alarmClip != null) {
            if (alarmClip.isRunning()) {
                alarmClip.stop();
            }
            alarmClip.setFramePosition(0);
        }
    }
}
