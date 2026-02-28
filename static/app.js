document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileUpload = document.getElementById('csv-upload');
    const uploadStatus = document.getElementById('upload-status');
    const defaultDesc = document.getElementById('default-description');
    const ecgCanvas = document.getElementById('ecgChart');
    const chartPlaceholder = document.getElementById('chart-placeholder');
    const chatBox = document.getElementById('chat-box');
    const chatInput = document.getElementById('chat-input');
    const sendBtn = document.getElementById('send-btn');
    const sysStatus = document.getElementById('sys-status');

    let ecgChartInstance = null;
    let currentContext = null;

    // File Drag & Drop Handlers
    dropZone.addEventListener('click', () => fileUpload.click());

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
        dropZone.addEventListener(evt, (e) => { e.preventDefault(); e.stopPropagation(); });
    });

    dropZone.addEventListener('dragover', () => {
        dropZone.style.borderColor = '#06b6d4';
        dropZone.style.background = 'rgba(6, 182, 212, 0.1)';
    });

    ['dragleave', 'drop'].forEach(evt => {
        dropZone.addEventListener(evt, () => {
            dropZone.style.borderColor = '';
            dropZone.style.background = '';
        });
    });

    dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });

    fileUpload.addEventListener('change', (e) => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });

    async function handleFile(file) {
        if (!file.name.toLowerCase().endsWith('.csv')) {
            uploadStatus.textContent = 'Invalid format. Use .csv';
            uploadStatus.style.color = '#ef4444';
            return;
        }

        uploadStatus.textContent = 'Processing Data Stream...';
        uploadStatus.style.color = '#94a3b8';

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/api/upload-ecg', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error('Backend rejection');

            const data = await response.json();

            // Success State
            uploadStatus.innerHTML = '<i class="ri-check-line"></i> Payload Active';
            uploadStatus.style.color = '#10b981';
            sysStatus.textContent = 'Live Telemetry';
            sysStatus.parentElement.style.color = '#10b981';

            // Format insight with highlighting
            const descHtml = data.description
                .replace(/mean value of ([0-9.-]+)/, 'mean value of <span style="color:#06b6d4; font-weight:700;">$1</span>')
                .replace(/standard deviation of ([0-9.-]+)/, 'standard deviation of <span style="color:#8b5cf6; font-weight:700;">$1</span>');

            defaultDesc.innerHTML = `<strong style="color: #f8fafc; font-size:1.1rem; margin-bottom: 0.5rem; display:block;">Structural Matrix Valid</strong> ${descHtml}`;

            currentContext = `File loaded: ${data.filename}. ${data.description}`;

            // Render Chart
            renderChart(data.labels, data.values);

            // AI Intro Msg
            setTimeout(() => {
                appendMsg('ai', `I've successfully mapped the spatial parameters from **${data.filename}**. The signal demonstrates a valid structural matrix. Which segment would you like to analyze?`);
            }, 1200);

        } catch (error) {
            uploadStatus.textContent = `Upload failed: Internal Error`;
            uploadStatus.style.color = '#ef4444';
        }
    }

    function renderChart(labels, values) {
        chartPlaceholder.style.display = 'none';
        ecgCanvas.style.display = 'block';

        if (ecgChartInstance) ecgChartInstance.destroy();

        const ctx = ecgCanvas.getContext('2d');

        // Cybernetics Gradient
        const strokeGradient = ctx.createLinearGradient(0, 0, ecgCanvas.width, 0);
        strokeGradient.addColorStop(0, '#ec4899'); // Neon pink
        strokeGradient.addColorStop(0.5, '#8b5cf6'); // Neon purple
        strokeGradient.addColorStop(1, '#06b6d4'); // Neon cyan

        // Glow under the line
        const fillGradient = ctx.createLinearGradient(0, 0, 0, ecgCanvas.height);
        fillGradient.addColorStop(0, 'rgba(6, 182, 212, 0.25)'); // Cyan top
        fillGradient.addColorStop(1, 'rgba(6, 182, 212, 0)'); // Fade out

        Chart.defaults.color = '#94a3b8';
        Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";

        ecgChartInstance = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [{
                    label: 'ECG Amplitude (mV)',
                    data: values,
                    borderColor: strokeGradient,
                    borderWidth: 3,
                    pointRadius: 0,
                    pointHoverRadius: 6,
                    pointHoverBackgroundColor: '#fff',
                    pointHoverBorderColor: '#06b6d4',
                    pointHoverBorderWidth: 3,
                    tension: 0.4, // Smooth curve
                    backgroundColor: fillGradient,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: {
                    duration: 3000, // Cinematic fill
                    easing: 'easeOutExpo',
                    y: {
                        from: (ctx) => {
                            if (ctx.type === 'data') {
                                if (ctx.mode === 'default' && !ctx.dropped) {
                                    ctx.dropped = true;
                                    return 0;
                                }
                            }
                        }
                    }
                },
                layout: { padding: { left: -10, bottom: -10 } },
                scales: {
                    x: {
                        grid: { display: false, drawBorder: false },
                        ticks: { display: false }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                        border: { display: false }
                    }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        backgroundColor: 'rgba(15, 15, 20, 0.95)',
                        titleColor: '#fff',
                        bodyColor: '#06b6d4',
                        borderColor: 'rgba(255, 255, 255, 0.1)',
                        borderWidth: 1,
                        padding: 14,
                        cornerRadius: 12,
                        titleFont: { size: 14, weight: '700' },
                        bodyFont: { size: 15, weight: '600' },
                        displayColors: false,
                        callbacks: {
                            label: function (context) {
                                return `Value: ${context.parsed.y} mV`;
                            }
                        }
                    }
                },
                interaction: { mode: 'nearest', axis: 'x', intersect: false }
            }
        });
    }

    // Chat Mechanics
    function appendMsg(sender, text) {
        removeTypingIndicator();

        const msgDiv = document.createElement('div');
        msgDiv.className = `msg ${sender}`;

        const icon = sender === 'ai' ? '<i class="ri-robot-2-fill"></i>' : '<i class="ri-user-smile-fill"></i>';

        // Parse basic markdown-like bolding for visual flair
        const formattedText = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

        msgDiv.innerHTML = `
            <div class="msg-avatar">${icon}</div>
            <div class="msg-bubble"><p>${formattedText}</p></div>
        `;

        chatBox.appendChild(msgDiv);
        scrollToBottom();
    }

    function showTyping() {
        if (document.getElementById('typing-indicator')) return;

        const msgDiv = document.createElement('div');
        msgDiv.className = 'msg ai';
        msgDiv.id = 'typing-indicator';
        msgDiv.innerHTML = `
            <div class="msg-avatar"><i class="ri-robot-2-fill"></i></div>
            <div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>
        `;
        chatBox.appendChild(msgDiv);
        scrollToBottom();
    }

    function removeTypingIndicator() {
        const typing = document.getElementById('typing-indicator');
        if (typing) typing.remove();
    }

    function scrollToBottom() {
        chatBox.scrollTo({ top: chatBox.scrollHeight, behavior: 'smooth' });
    }

    async function sendMessage() {
        const text = chatInput.value.trim();
        if (!text) return;

        const apiKey = document.getElementById('api-key-input').value.trim();

        appendMsg('user', text);
        chatInput.value = '';
        showTyping();

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: text,
                    context: currentContext,
                    api_key: apiKey
                })
            });

            if (!response.ok) {
                if (response.status === 401) {
                    throw new Error('Authentication rejected by OpenAI. Check your API key.');
                }
                throw new Error('Transmission failure');
            }

            const data = await response.json();

            // Simulated processing delay
            setTimeout(() => {
                appendMsg('ai', data.response);
            }, 600 + Math.random() * 800);

        } catch (err) {
            setTimeout(() => {
                appendMsg('ai', 'Connection interference detected. Retrying handshake...');
            }, 1000);
        }
    }

    sendBtn.addEventListener('click', sendMessage);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });
});
