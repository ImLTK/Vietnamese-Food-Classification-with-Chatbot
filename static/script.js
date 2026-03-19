// ── DOM Elements ──────────────────────────────────────────────────────────────
const uploadBox      = document.getElementById('upload-box');
const fileInput      = document.getElementById('file-input');
const imagePreview   = document.getElementById('image-preview');
const removeImageBtn = document.getElementById('remove-image-btn');
const predictBtn     = document.getElementById('predict-btn');
const predictionLabel= document.getElementById('prediction-label');
const dishNameEl     = document.getElementById('dish-name');
const welcomeState   = document.getElementById('welcome-state');
const messagesContainer = document.getElementById('messages-container');
const typingRow      = document.getElementById('typing-row');
const suggestions    = document.getElementById('suggestions');
const chatInput      = document.getElementById('chat-input');
const sendBtn        = document.getElementById('send-btn');

let currentFile = null;
let currentDish = null;

// ── Upload Handling ───────────────────────────────────────────────────────────

uploadBox.addEventListener('click', (e) => {
    if (e.target === removeImageBtn || removeImageBtn.contains(e.target)) return;
    fileInput.click();
});

uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFile(file);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) {
        handleFile(fileInput.files[0]);
    }
});

removeImageBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    currentFile = null;
    uploadBox.classList.remove('has-image');
    imagePreview.src = '';
    fileInput.value = '';
    predictBtn.disabled = true;
    predictionLabel.classList.remove('visible');
    dishNameEl.textContent = '';
});

function handleFile(file) {
    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        uploadBox.classList.add('has-image');
        predictBtn.disabled = false;
        predictionLabel.classList.remove('visible');
        dishNameEl.textContent = '';
    };
    reader.readAsDataURL(file);
}

// ── Prediction ────────────────────────────────────────────────────────────────

predictBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    predictBtn.classList.add('loading');
    predictBtn.disabled = true;
    predictionLabel.classList.remove('visible');

    const formData = new FormData();
    formData.append('image', currentFile);

    try {
        const res = await fetch('/predict', { method: 'POST', body: formData });
        const data = await res.json();

        if (data.error) {
            dishNameEl.textContent = 'Error';
            predictionLabel.classList.add('visible');
            return;
        }

        currentDish = data.dish_name;
        dishNameEl.textContent = currentDish;
        predictionLabel.classList.add('visible');

        // Activate chat
        activateChat(currentDish);
    } catch (err) {
        dishNameEl.textContent = 'Connection error';
        predictionLabel.classList.add('visible');
    } finally {
        predictBtn.classList.remove('loading');
        predictBtn.disabled = false;
    }
});

// ── Chat Activation ───────────────────────────────────────────────────────────

function activateChat(dishName) {
    welcomeState.style.display = 'none';
    messagesContainer.classList.add('active');
    messagesContainer.innerHTML = '';

    addMessage('bot', `That is <strong>${dishName}</strong>! What information can I provide you with?`);

    suggestions.classList.add('visible');
    chatInput.disabled = false;
    sendBtn.disabled = false;
    chatInput.placeholder = `Ask about ${dishName}...`;
    chatInput.focus();
}

// ── Messages ──────────────────────────────────────────────────────────────────

function addMessage(role, html) {
    const row = document.createElement('div');
    row.className = `message-row ${role}`;

    const inner = document.createElement('div');
    inner.className = 'message-inner';

    const avatar = document.createElement('div');
    avatar.className = 'message-avatar';
    if (role === 'bot') {
        const img = document.createElement('img');
        img.src = '/assets/robot.png';
        img.style.width = '100%';
        img.style.height = '100%';
        img.style.objectFit = 'contain';
        img.style.borderRadius = '50%';
        avatar.appendChild(img);
        avatar.style.background = 'transparent';
    } else {
        avatar.textContent = 'U';
    }

    const content = document.createElement('div');
    content.className = 'message-content';
    content.innerHTML = html;

    inner.appendChild(avatar);
    inner.appendChild(content);
    row.appendChild(inner);
    messagesContainer.appendChild(row);
    scrollToBottom();
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    });
}

// ── Send Message ──────────────────────────────────────────────────────────────

async function sendMessage(text) {
    if (!text.trim() || !currentDish) return;

    addMessage('user', escapeHtml(text));
    chatInput.value = '';

    typingRow.classList.add('visible');
    scrollToBottom();

    chatInput.disabled = true;
    sendBtn.disabled = true;

    try {
        const res = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text, dish_name: currentDish })
        });
        const data = await res.json();

        typingRow.classList.remove('visible');

        if (data.error) {
            addMessage('bot', 'Sorry, something went wrong. Please try again.');
        } else {
            addMessage('bot', formatBotResponse(data.response));
        }
    } catch (err) {
        typingRow.classList.remove('visible');
        addMessage('bot', 'Connection error. Please check the server and try again.');
    } finally {
        chatInput.disabled = false;
        sendBtn.disabled = false;
        chatInput.focus();
    }
}

chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage(chatInput.value);
    }
});

sendBtn.addEventListener('click', () => {
    sendMessage(chatInput.value);
});

document.querySelectorAll('.suggestion-chip').forEach(chip => {
    chip.addEventListener('click', () => {
        sendMessage(chip.getAttribute('data-query'));
    });
});

// ── Helpers ───────────────────────────────────────────────────────────────────

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatBotResponse(text) {
    let formatted = escapeHtml(text);
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    formatted = formatted.replace(/\n/g, '<br>');
    return formatted;
}
