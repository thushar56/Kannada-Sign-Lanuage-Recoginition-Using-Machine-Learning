document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const letterModeBtn = document.getElementById('letterMode');
    const sentenceModeBtn = document.getElementById('sentenceMode');
    const startBtn = document.getElementById('startBtn');
    const captureBtn = document.getElementById('captureBtn');
    const speakBtn = document.getElementById('speakBtn');
    const clearBtn = document.getElementById('clearBtn');
    const outputText = document.getElementById('outputText');
    const video = document.getElementById('webcam');
    video.style.filter = 'contrast(1.3) brightness(1.1) saturate(1.2)';
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    
    // State variables
    let isLetterMode = true;
    let isStreaming = false;
    let recognizedText = '';
    let mediaStream = null;
    let keypoints = [];
    let keypointHistory = [];
    let isCapturing = false;
    let hands = null;
    let isProcessing = false;
    let lastRecognitionTime = 0;
    const recognitionCooldown = 2000;
    let wordHistory = [];
    
    // Kannada letters and words from your model
    const letterClasses = ['ಕ', 'ಖ', 'ಗ', 'ಘ', 'ಙ', 'ಚ', 'ಛ', 'ಜ', 'ಝ', 'ಞ',
                          'ಟ', 'ಠ', 'ಡ', 'ಢ', 'ಣ', 'ತ', 'ಥ', 'ದ', 'ಧ', 'ನ',
                          'ಪ', 'ಫ', 'ಬ', 'ಭ', 'ಮ', 'ಯ', 'ರ', 'ಲ', 'ಳ', 'ವ',
                          'ಶ', 'ಷ', 'ಸ', 'ಹ'];
    
    const kannadaWords = ['ಆಡು', 'ಇದೀಯ', 'ಇಲ್ಲ', 'ಇಲ್ಲಿ', 'ಇವತ್ತು',
                          'ಎಲ್ಲಿ', 'ಎಲ್ಲಿಗೆ', 'ಏಕೆ', 'ಏನು', 'ಕುಳಿತುಕೊ',
                         'ಕೇಳು', 'ಗಲಾಟೆ', 'ಜೊತೆ', 'ತಿಂದೆ', 'ತೆಗೆದುಕೋ',
                         'ನಾನು', 'ನಿಧವಾಗಿ', 'ನಿನ್ನ', 'ನೀನು', 'ಪುಸ್ತಕ',
                         'ಬಂದರು', 'ಮಾಡಬೇಡಿ', 'ಮಾತು', 'ಯಾರು', 'ವಾಸವಾಗಿ',
                         'ಸುಮ್ಮನೆ', 'ಹೆಚ್ಚು', 'ಹೋಗಿದ್ದೆ'];
    
    // First, test the server connection
    testServerConnection();
    
    async function testServerConnection() {
        try {
            console.log("Testing server connection...");
            const response = await fetch('http://localhost:5000/api/test', {
                method: 'GET'
            });
            
            if (response.ok) {
                const result = await response.json();
                console.log("Server connection test successful:", result);
            } else {
                console.error(`Server test failed with status ${response.status}`);
                alert("Warning: Cannot connect to the recognition server. The app may not work correctly.");
            }
        } catch (error) {
            console.error("Error testing server connection:", error);
            alert("Warning: Cannot connect to the recognition server. The app may not work correctly.");
        }
    }
    
    // Mode selection
    letterModeBtn.addEventListener('click', () => {
        isLetterMode = true;
        letterModeBtn.classList.add('active');
        sentenceModeBtn.classList.remove('active');
        resetCapture();
    });
    
    sentenceModeBtn.addEventListener('click', () => {
        isLetterMode = false;
        sentenceModeBtn.classList.add('active');
        letterModeBtn.classList.remove('active');
        resetCapture();
    });
    
    // Start webcam
    startBtn.addEventListener('click', async () => {
        try {
            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 1280 },
                    height: { ideal: 480 },
                    facingMode: 'user',
                    frameRate: { ideal: 30 },
                    focusMode: "manual"
                },
                audio: false
            });
            
            video.srcObject = mediaStream;
            
            video.onloadedmetadata = () => {
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;
                isStreaming = true;
                startBtn.disabled = true;
                captureBtn.disabled = false;
                clearBtn.disabled = false;
                
                // Start hand tracking
                initHandTracking();
            };
        } catch (error) {
            console.error('Error accessing webcam:', error);
            alert('Error accessing webcam. Please make sure you have given permission.');
        }
    });
    
    // Initialize hand tracking with MediaPipe
    async function initHandTracking() {
        try {
            console.log("Initializing hand tracking...");
            
            // Make sure MediaPipe is loaded
            if (!window.Hands) {
                console.error("MediaPipe Hands not loaded!");
                alert("MediaPipe Hands library not loaded. Please check your internet connection.");
                return;
            }
            
            hands = new Hands({
                locateFile: (file) => {
                    return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
                }
            });
            
            hands.setOptions({
                maxNumHands: 2,
                modelComplexity: 1,
                minDetectionConfidence: 0.7,
                minTrackingConfidence: 0.7
            });
            
            hands.onResults(onHandResults);
            
            // Start processing frames
            const camera = new Camera(video, {
                onFrame: async () => {
                    if (hands) {
                        await hands.send({image: video});
                    }
                },
                width: 640,
                height: 480
            });
            
            camera.start();
            console.log("Hand tracking initialized successfully");
            
        } catch (error) {
            console.error("Error initializing hand tracking:", error);
            alert("Error initializing hand tracking. See console for details.");
        }
    }
    
    // Process hand tracking results
    function onHandResults(results) {
        // Draw the video frame first
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        
        // Format keypoints for our model - initialize with zeros for two hands
        const formattedFrame = Array(2).fill().map(() => Array(21).fill().map(() => [0, 0, 0]));
        
        // Check if we have hand landmarks
        if (results.multiHandLandmarks) {
            // Process up to 2 hands
            for (let handIndex = 0; handIndex < Math.min(results.multiHandLandmarks.length, 2); handIndex++) {
                const landmarks = results.multiHandLandmarks[handIndex];
                
                // Draw the hand landmarks
                drawConnectors(ctx, landmarks, HAND_CONNECTIONS, {color: '#00FF00', lineWidth: 2});
                drawLandmarks(ctx, landmarks, {color: '#FF0000', lineWidth: 1});
                
                // Format keypoints for our model - in the format expected by the model
                for (let i = 0; i < landmarks.length; i++) {
                    const landmark = landmarks[i];
                    formattedFrame[handIndex][i] = [landmark.x, landmark.y, landmark.z];
                }
            }
        }
        
        // Store current keypoints in the format expected by the model
        keypoints = formattedFrame;
        console.log("Captured keypoints:", JSON.stringify(formattedFrame));

        
        // If we're actively capturing, add to history
        if (isCapturing && !isProcessing) {
            keypointHistory.push(formattedFrame);
            
            // If we have enough frames, process the sequence
            if (keypointHistory.length >= 45) {
                // Only process if we're not already processing and cooldown has passed
                const currentTime = Date.now();
                if (!isProcessing && (currentTime - lastRecognitionTime > recognitionCooldown)) {
                    processKeypointSequence();
                }
            }
        }
        
        // Add a hand position guide
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
        ctx.lineWidth = 2;
        ctx.strokeRect(
            canvas.width * 0.25,
            canvas.height * 0.25,
            canvas.width * 0.5,
            canvas.height * 0.5
        );
        
        // Display capture status
        if (isCapturing) {
            ctx.fillStyle = 'rgba(255, 0, 0, 0.5)';
            ctx.fillRect(10, 10, 20, 20);
            ctx.fillStyle = 'white';
            ctx.font = '16px Arial';
            ctx.fillText('Recording...', 40, 25);
            
            // Show frame count
            ctx.fillText(`Frames: ${keypointHistory.length}/45`, 40, 50);
        }
    }
    
    // Capture and recognize sign
    captureBtn.addEventListener('click', () => {
        if (!isStreaming) return;
        
        if (!isCapturing) {
            // Start capturing
            isCapturing = true;
            keypointHistory = [];
            captureBtn.textContent = "Stop Capturing";
            console.log("Started capturing keypoints");
            
            // Set a timeout to automatically stop capturing after 3 seconds
            setTimeout(() => {
                if (isCapturing) {
                    stopCapturing();
                }
            }, 9000);
            
        } else {
            // Stop capturing
            stopCapturing();
        }
    });
    
    function stopCapturing() {
        isCapturing = false;
        captureBtn.textContent = "Capture Sign";
        console.log("Stopped capturing keypoints");
        
        // Process the captured sequence
        if (keypointHistory.length > 0 && !isProcessing) {
            console.log(`Processing ${keypointHistory.length} frames of keypoints`);
            processKeypointSequence();
        } else {
            console.log("No keypoints captured or already processing");
        }
    }
    
    // Process the captured keypoint sequence
    async function processKeypointSequence() {
        // Set processing flag to prevent multiple simultaneous processing
        isProcessing = true;
        lastRecognitionTime = Date.now();
        
        console.log("Processing keypoint sequence...");
        
        try {
            if (isLetterMode) {
                // For letter mode, we only need one frame (the latest)
                const latestFrame = keypointHistory[keypointHistory.length - 1];
                
                // Flatten the keypoints for the letter model
                const flattenedKeypoints = [];
                for (let handIndex = 0; handIndex < latestFrame.length; handIndex++) {
                    for (let i = 0; i < latestFrame[handIndex].length; i++) {
                        flattenedKeypoints.push(latestFrame[handIndex][i][0]); // x
                        flattenedKeypoints.push(latestFrame[handIndex][i][1]); // y
                        flattenedKeypoints.push(latestFrame[handIndex][i][2]); // z
                    }
                }
                
                console.log(`Prepared letter keypoints with length ${flattenedKeypoints.length}`);
                
                // First, try the test endpoint to verify connectivity
                await testSimpleRequest(flattenedKeypoints);
                
                // Send to backend model
                const result = await sendToModel(flattenedKeypoints);
                console.log(`Received letter prediction:`, result);
                
                if (result && result.prediction) {
                    updateRecognizedText(result.prediction);
                } else {
                    console.log("No valid prediction received");
                }
            } else {
                // For word mode, we need the sequence in the correct format
                // Ensure we have exactly 45 frames (as per your model input shape)
                let sequence = keypointHistory.slice(0, 45);
                
                // If we have fewer than 45 frames, duplicate the last frame
                while (sequence.length < 45) {
                    sequence.push(sequence[sequence.length - 1] ||
                          Array(2).fill().map(() => Array(21).fill().map(() => [0, 0, 0])));
                }
                
                console.log(`Prepared word sequence with ${sequence.length} frames`);
                
                // First, try the test endpoint to verify connectivity
                await testSimpleRequest(sequence[0]);
                
                // Send to backend model
                const result = await sendToModel(sequence);
                console.log(`Received word prediction:`, result);
                
                if (result && result.prediction) {
                    updateRecognizedText(result.prediction);
                } else {
                    console.log("No valid prediction received");
                }
            }
        } catch (error) {
            console.error("Error processing keypoint sequence:", error);
        }
        
        // Reset for next capture
        keypointHistory = [];
        isProcessing = false;
        
        // For letter mode, automatically stop capturing after a successful recognition
        if (isLetterMode) {
            isCapturing = false;
            captureBtn.textContent = "Capture Sign";
        }
    }
    
    // Test simple request to verify server connectivity
    async function testSimpleRequest(sampleData) {
        try {
            console.log("Testing simple request to server...");
            
            // Create a simplified test object
            const testData = {
                test: true,
                sample: sampleData.slice(0, 10) // Just send a small sample
            };
            
            const response = await fetch('http://localhost:5000/api/test', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(testData)
            });
            
            if (!response.ok) {
                throw new Error(`Test request failed with status ${response.status}`);
            }
            
            const result = await response.json();
            console.log("Test request successful:", result);
            return true;
        } catch (error) {
            console.error("Test request failed:", error);
            return false;
        }
    }
    
    // Send data to model with improved error handling
    async function sendToModel(data) {
        const url = isLetterMode
            ? 'http://localhost:5000/api/predict'
            : 'http://localhost:5000/api/predict_word';

        try {
            console.log("Sending data to backend...");
            console.log(`Mode: ${isLetterMode ? 'letter' : 'word'}`);
            console.log("Data shape being sent:", {
                isLetterMode,
                shape: Array.isArray(data)
                    ? `${data.length} frames → ${Array.isArray(data[0]) ? data[0].length : 'N/A'} hands`
                    : `flat array length = ${data.length}`
            });

            console.log("Letter mode?", isLetterMode);
            console.log("Sending to:", url);
            console.log("Data shape:", Array.isArray(data) ? data.length : "not array");

            const payload = isLetterMode
                ? { data: data }
                : { sequence: data };

            const response = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify( payload )
                });


            if (!response.ok) {
                const errorText = await response.text();
                console.error(`API request failed with status ${response.status}: ${errorText}`);
                throw new Error(`API request failed with status ${response.status}`);
            }

            const result = await response.json();
            console.log("API response:", result);

            if (result.error) {
                console.error("API returned error:", result.error);
                throw new Error(result.error);
            }

            return result;

        } catch (error) {
            console.error("Error sending to model:", error);
            alert("Error connecting to the recognition server. See console for details.");

            // Fallback prediction
            if (isLetterMode) {
                const randomIndex = Math.floor(Math.random() * letterClasses.length);
                return {
                    prediction: letterClasses[randomIndex],
                    confidence: 0.5,
                    message: "Random fallback (API error)"
                };
            } else {
                const randomIndex = Math.floor(Math.random() * kannadaWords.length);
                return {
                    prediction: kannadaWords[randomIndex],
                    confidence: 0.5,
                    message: "Random fallback (API error)"
                };
            }
        }
    }
    
    // Update the recognized text based on prediction
    function updateRecognizedText(prediction) {
        if (!prediction) return;
        
        if (isLetterMode) {
            // For letter mode, append the letter to the existing text
            recognizedText += prediction;
        } else {
            // For word mode, add the word to the word history and rebuild the sentence
            wordHistory.push(prediction);
            recognizedText = wordHistory.join(' '); // Join words with spaces
        }
        
        outputText.textContent = recognizedText;
        speakBtn.disabled = false;
    }
    
    // Text-to-speech for Kannada
    speakBtn.addEventListener('click', () => {
        if (!recognizedText) return;
        
        // Check if browser supports speech synthesis
        if ('speechSynthesis' in window) {
            const utterance = new SpeechSynthesisUtterance(recognizedText);
            utterance.lang = 'kn-IN'; // Kannada language code
            
            // Get available voices
            const voices = window.speechSynthesis.getVoices();
            
            // Try to find a Kannada voice
            const kannadaVoice = voices.find(voice => voice.lang === 'kn-IN');
            if (kannadaVoice) {
                utterance.voice = kannadaVoice;
            }
            
            window.speechSynthesis.speak(utterance);
        } else {
            alert('Sorry, your browser does not support text-to-speech!');
        }
    });
    
    // Clear recognized text
    clearBtn.addEventListener('click', async () => {
        try {
            // Call the clear API endpoint to reset any server-side state
            const url = isLetterMode
                ? 'http://localhost:5000/api/predict'
                : 'http://localhost:5000/api/predict_word';

            const payload = isLetterMode
                ? { data: [] }
                : { sequence: [] };

            const response = await fetch(url, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            });
            
            if (!response.ok) {
                console.error(`Clear API request failed with status ${response.status}`);
            } else {
                console.log("Server state reset");
            }
        } catch (error) {
            console.error("Error calling clear API:", error);
        }
        
        // Reset UI state
        recognizedText = '';
        wordHistory = []; // Clear the word history
        outputText.textContent = '';
        speakBtn.disabled = true;
        resetCapture();
    });
    
    // Reset capture state
    function resetCapture() {
        isCapturing = false;
        isProcessing = false;
        keypointHistory = [];
        captureBtn.textContent = "Capture Sign";
    }
    
    // Ensure voices are loaded (needed for some browsers)
    window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
    };
    
    // Clean up when leaving the page
    window.addEventListener('beforeunload', () => {
        if (mediaStream) {
            mediaStream.getTracks().forEach(track => track.stop());
        }
    });
});

// 🔁 Check every 2 seconds if full sentence is ready from backend
setInterval(() => {
    fetch('http://localhost:5000/api/get_sentence')
        .then(res => res.json())
        .then(data => {
            if (data.sentence && data.sentence !== "") {
                document.getElementById("outputText").innerText = data.sentence;
            }
        });
}, 2000);  // checks every 2 seconds

