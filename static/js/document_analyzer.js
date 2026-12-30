/**
 * document_analyzer.js
 * Modular frontend controller for the isolated RAG-based Document Analyzer.
 */

(function () {
  const rootEl = document.getElementById('documentAnalyzerRoot');
  if (!rootEl) return;

  const csrfToken = rootEl.dataset.csrfToken || '';

  const fileInput = document.getElementById('daFileInput');
  const dropzone = document.getElementById('daDropzone');
  const statusBadge = document.getElementById('daStatusBadge');
  const uploadErrorBox = document.getElementById('daUploadError');
  const activeDocCard = document.getElementById('daActiveDocCard');
  const docFilenameEl = document.getElementById('daDocFilename');
  const docMetaEl = document.getElementById('daDocMeta');
  const docPagesEl = document.getElementById('daDocPages');
  const docChunksEl = document.getElementById('daDocChunks');
  const docSizeEl = document.getElementById('daDocSize');
  const replaceDocBtn = document.getElementById('daReplaceDocBtn');
  const clearDocBtn = document.getElementById('daClearDocBtn');

  const chatMessagesEl = document.getElementById('daChatMessages');
  const chatForm = document.getElementById('daChatForm');
  const chatInput = document.getElementById('daChatInput');
  const sendBtn = document.getElementById('daSendBtn');

  let activeDocument = null;
  let chatHistory = [];
  let isUploading = false;
  let isQuerying = false;

  const STARTER_PROMPTS = [
    'Summarize the key clinical findings in this document.',
    'What medications, dosages, or treatments are mentioned?',
    'What diagnostic tests, lab results, or follow-up steps are documented?'
  ];

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function normalizeClinicalSymbols(escapedText) {
    let out = String(escapedText || '');
    out = out.replace(/\\geq?(?![a-zA-Z])/g, '≥');
    out = out.replace(/\\leq?(?![a-zA-Z])/g, '≤');
    out = out.replace(/\\pm(?![a-zA-Z])/g, '±');
    out = out.replace(/\\approx(?![a-zA-Z])/g, '≈');
    out = out.replace(/\\times(?![a-zA-Z])/g, '×');
    out = out.replace(/\\mu(?![a-zA-Z])/g, 'μ');
    out = out.replace(/\\%/g, '%');
    out = out.replace(/\\(?:text|mathrm|mathbf)\{([^{}]+)\}/g, '$1');
    out = out.replace(/\\[,;: ]/g, ' ');
    // Unwrap inline $...$ spans containing clinical/comparison symbols while preserving $50 currency
    out = out.replace(/\$([^$\n]*(?:[≥≤±≈×μ%]|&lt;|&gt;)[^$\n]*)\$/g, (_, inner) =>
      inner.trim().replace(/[ \t]{2,}/g, ' ')
    );
    return out;
  }

  function formatAnswerHtml(text) {
    const escaped = normalizeClinicalSymbols(escapeHtml(text));
    const lines = escaped.split('\n');
    let html = '';
    const listStack = []; // Array of { indent, liOpen }

    function closeListLevel() {
      const top = listStack.pop();
      if (!top) return;
      if (top.liOpen) html += '</li>';
      html += '</ul>';
    }

    function closeAllLists() {
      while (listStack.length > 0) {
        closeListLevel();
      }
    }

    for (const rawLine of lines) {
      const expanded = rawLine.replace(/\t/g, '  ');
      const indentMatch = expanded.match(/^(\s*)/);
      const indent = indentMatch ? indentMatch[1].length : 0;
      const line = expanded.trim();
      const formattedLine = line.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
      const bulletMatch = formattedLine.match(/^(?:-|•|\*)\s+(.*)$/);

      if (bulletMatch) {
        const itemContent = bulletMatch[1];
        if (listStack.length === 0) {
          html += '<ul style="margin: 6px 0 8px 18px; padding-left: 16px;">';
          listStack.push({ indent, liOpen: false });
        } else if (indent > listStack[listStack.length - 1].indent) {
          const depth = listStack.length;
          const marker = depth === 1 ? 'circle' : 'square';
          html += `<ul style="margin: 4px 0 4px 20px; padding-left: 16px; list-style-type: ${marker};">`;
          listStack.push({ indent, liOpen: false });
        } else {
          while (listStack.length > 1 && indent < listStack[listStack.length - 1].indent) {
            closeListLevel();
          }
        }

        const current = listStack[listStack.length - 1];
        if (current.liOpen) {
          html += '</li>';
        }
        html += `<li>${itemContent}`;
        current.liOpen = true;
      } else {
        closeAllLists();
        if (formattedLine.length > 0) {
          html += `<p>${formattedLine}</p>`;
        }
      }
    }

    closeAllLists();
    return html || `<p>${escaped}</p>`;
  }

  function formatBytes(bytes) {
    if (!bytes || bytes < 1024) return `${bytes || 0} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setStatus(mode, label) {
    statusBadge.className = 'da-status-badge';
    if (mode === 'processing') {
      statusBadge.classList.add('da-status-processing');
      statusBadge.innerHTML = `<span class="da-spinner"></span><span>${escapeHtml(label)}</span>`;
    } else if (mode === 'ready') {
      statusBadge.classList.add('da-status-ready');
      statusBadge.innerHTML = `<i data-lucide="check-circle-2"></i><span>${escapeHtml(label)}</span>`;
    } else {
      statusBadge.classList.add('da-status-idle');
      statusBadge.innerHTML = `<i data-lucide="file-clock"></i><span>${escapeHtml(label)}</span>`;
    }
    if (window.lucide) lucide.createIcons();
  }

  function showUploadError(message) {
    if (!message) {
      uploadErrorBox.style.display = 'none';
      uploadErrorBox.textContent = '';
      return;
    }
    uploadErrorBox.style.display = 'flex';
    uploadErrorBox.innerHTML = `<i data-lucide="alert-circle" style="flex-shrink:0;"></i><span>${escapeHtml(message)}</span>`;
    if (window.lucide) lucide.createIcons();
  }

  function updateControlsState() {
    const ready = Boolean(activeDocument) && !isUploading;
    chatInput.disabled = !ready || isQuerying;
    sendBtn.disabled = !ready || isQuerying;
    if (!activeDocument) {
      chatInput.placeholder = 'Upload a PDF, DOCX, or TXT document first to start asking questions...';
    } else if (isQuerying) {
      chatInput.placeholder = 'Retrieving relevant sections from your document...';
    } else {
      chatInput.placeholder = `Ask a question about ${activeDocument.filename}... (Enter to send)`;
    }
  }

  function renderDocumentPanel() {
    if (isUploading) {
      setStatus('processing', 'Processing & Indexing...');
      activeDocCard.style.display = activeDocument ? 'flex' : 'none';
      dropzone.style.display = 'none';
    } else if (activeDocument) {
      setStatus('ready', 'Ready for Q&A');
      dropzone.style.display = 'none';
      activeDocCard.style.display = 'flex';
      docFilenameEl.textContent = activeDocument.filename;
      docMetaEl.textContent = `Isolated session index · ${activeDocument.char_count.toLocaleString()} characters extracted`;
      docPagesEl.textContent = String(activeDocument.total_pages || 1);
      docChunksEl.textContent = String(activeDocument.chunk_count || 0);
      docSizeEl.textContent = formatBytes(activeDocument.file_size_bytes);
    } else {
      setStatus('idle', 'No Document Loaded');
      activeDocCard.style.display = 'none';
      dropzone.style.display = 'flex';
    }
    updateControlsState();
  }

  function renderChatWindow() {
    chatMessagesEl.innerHTML = '';

    if (!activeDocument) {
      const empty = document.createElement('div');
      empty.className = 'da-empty-chat';
      empty.innerHTML = `
        <div class="da-empty-icon"><i data-lucide="file-search" style="width:26px;height:26px;"></i></div>
        <h3>Upload a Document to Begin</h3>
        <p>Upload a medical letter, clinical note, research article, or guideline (PDF, DOCX, or TXT). Answers are grounded strictly in your uploaded document.</p>
      `;
      chatMessagesEl.appendChild(empty);
      if (window.lucide) lucide.createIcons();
      return;
    }

    if (!chatHistory || chatHistory.length === 0) {
      const emptyReady = document.createElement('div');
      emptyReady.className = 'da-empty-chat';
      emptyReady.innerHTML = `
        <div class="da-empty-icon"><i data-lucide="message-square-text" style="width:26px;height:26px;"></i></div>
        <h3>Document Ready: ${escapeHtml(activeDocument.filename)}</h3>
        <p>Indexed ${activeDocument.chunk_count} overlapping excerpts across ${activeDocument.total_pages} page(s). Ask any question below or choose a quick prompt:</p>
        <div class="da-prompt-chips">
          ${STARTER_PROMPTS.map(
            (p) => `<button type="button" class="da-prompt-chip" data-prompt="${escapeHtml(p)}">${escapeHtml(p)}</button>`
          ).join('')}
        </div>
      `;
      chatMessagesEl.appendChild(emptyReady);
      emptyReady.querySelectorAll('.da-prompt-chip').forEach((btn) => {
        btn.addEventListener('click', () => {
          sendQuestion(btn.dataset.prompt || '');
        });
      });
      if (window.lucide) lucide.createIcons();
      return;
    }

    chatHistory.forEach((msg, idx) => {
      const wrapper = document.createElement('div');
      const isUser = msg.role === 'user';
      wrapper.className = `da-msg ${isUser ? 'da-msg-user' : 'da-msg-assistant'}`;

      const label = document.createElement('div');
      label.className = 'da-msg-label';
      label.innerHTML = isUser
        ? '<i data-lucide="user" style="width:12px;height:12px;"></i><span>You</span>'
        : '<i data-lucide="bot" style="width:12px;height:12px;color:var(--primary);"></i><span>Document Analyzer AI</span>';
      wrapper.appendChild(label);

      const bubble = document.createElement('div');
      bubble.className = 'da-bubble';
      bubble.innerHTML = isUser ? `<p>${escapeHtml(msg.content)}</p>` : formatAnswerHtml(msg.content);
      wrapper.appendChild(bubble);

      if (!isUser) {
        const actionsBar = document.createElement('div');
        actionsBar.className = 'da-msg-actions';

        const simplifyBtn = document.createElement('button');
        simplifyBtn.type = 'button';
        simplifyBtn.className = 'da-simplify-btn';
        if (msg.isSimplifying) {
          simplifyBtn.disabled = true;
          simplifyBtn.innerHTML = '<span class="da-spinner" style="width:12px;height:12px;"></span><span>Simplifying...</span>';
        } else if (msg.simplifiedText && msg.showSimplified) {
          simplifyBtn.innerHTML = '<i data-lucide="eye-off" style="width:12px;height:12px;"></i><span>Hide Simple</span>';
        } else if (msg.simplifiedText) {
          simplifyBtn.innerHTML = '<i data-lucide="align-left" style="width:12px;height:12px;"></i><span>Show Simple</span>';
        } else {
          simplifyBtn.innerHTML = '<i data-lucide="align-left" style="width:12px;height:12px;"></i><span>Simplify</span>';
        }

        simplifyBtn.addEventListener('click', async () => {
          if (msg.isSimplifying) return;
          if (msg.simplifiedText) {
            msg.showSimplified = !msg.showSimplified;
            renderChatWindow();
            return;
          }
          msg.isSimplifying = true;
          msg.simplifyError = '';
          renderChatWindow();
          try {
            const resp = await fetch('/api/rag/simplify', {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': csrfToken
              },
              body: JSON.stringify({
                original_answer: msg.content,
                context_chunks: Array.isArray(msg.sources) ? msg.sources : [],
                csrf_token: csrfToken
              })
            });
            const data = await resp.json();
            if (!resp.ok || !data.success) {
              msg.simplifyError = data.error || 'Could not simplify response.';
            } else {
              msg.simplifiedText = data.simplified_text;
              msg.showSimplified = true;
            }
          } catch (err) {
            msg.simplifyError = 'Network error while simplifying response.';
          } finally {
            msg.isSimplifying = false;
            renderChatWindow();
          }
        });
        actionsBar.appendChild(simplifyBtn);

        if (Array.isArray(msg.sources) && msg.sources.length > 0) {
          const listId = `da-src-list-${idx}`;
          const toggleBtn = document.createElement('button');
          toggleBtn.type = 'button';
          toggleBtn.className = 'da-sources-toggle';
          toggleBtn.setAttribute('aria-expanded', 'false');
          toggleBtn.setAttribute('data-target', listId);
          toggleBtn.innerHTML = `<i data-lucide="book-open-check" style="width:13px;height:13px;"></i><span>View ${msg.sources.length} document excerpt(s)</span>`;
          actionsBar.appendChild(toggleBtn);
          wrapper.appendChild(actionsBar);

          if (msg.simplifiedText && msg.showSimplified) {
            const callout = document.createElement('div');
            callout.className = 'da-simple-callout';
            callout.innerHTML = `
              <div class="da-simple-callout-head">
                <i data-lucide="align-left" style="width:12px;height:12px;"></i>
                <span>Simple Explanation</span>
              </div>
              <div>${formatAnswerHtml(msg.simplifiedText)}</div>
            `;
            wrapper.appendChild(callout);
          } else if (msg.simplifyError) {
            const errBox = document.createElement('div');
            errBox.className = 'da-alert da-alert-error';
            errBox.style.marginTop = '4px';
            errBox.textContent = msg.simplifyError;
            wrapper.appendChild(errBox);
          }

          const sourcesList = document.createElement('div');
          sourcesList.id = listId;
          sourcesList.className = 'da-sources-list';
          sourcesList.style.display = 'none';
          sourcesList.innerHTML = msg.sources
            .map(
              (src) => `
            <div class="da-source-item">
              <div class="da-source-head">
                <span>Page ${src.page} · Excerpt #${src.chunk_index}</span>
                <span>Match: ${Math.round((src.similarity || 0) * 100)}%</span>
              </div>
              <div class="da-source-text">${escapeHtml(src.snippet)}</div>
            </div>
          `
            )
            .join('');
          toggleBtn.addEventListener('click', () => {
            const expanded = sourcesList.style.display !== 'none';
            sourcesList.style.display = expanded ? 'none' : 'flex';
            toggleBtn.setAttribute('aria-expanded', String(!expanded));
          });
          wrapper.appendChild(sourcesList);
        } else {
          wrapper.appendChild(actionsBar);
          if (msg.simplifiedText && msg.showSimplified) {
            const callout = document.createElement('div');
            callout.className = 'da-simple-callout';
            callout.innerHTML = `
              <div class="da-simple-callout-head">
                <i data-lucide="align-left" style="width:12px;height:12px;"></i>
                <span>Simple Explanation</span>
              </div>
              <div>${formatAnswerHtml(msg.simplifiedText)}</div>
            `;
            wrapper.appendChild(callout);
          } else if (msg.simplifyError) {
            const errBox = document.createElement('div');
            errBox.className = 'da-alert da-alert-error';
            errBox.style.marginTop = '4px';
            errBox.textContent = msg.simplifyError;
            wrapper.appendChild(errBox);
          }
        }
      }

      chatMessagesEl.appendChild(wrapper);
    });

    if (isQuerying) {
      const loadingRow = document.createElement('div');
      loadingRow.className = 'da-msg da-msg-assistant';
      loadingRow.innerHTML = `
        <div class="da-typing">
          <span class="da-spinner"></span>
          <span>Retrieving excerpts and generating grounded answer...</span>
        </div>
      `;
      chatMessagesEl.appendChild(loadingRow);
    }

    if (window.lucide) lucide.createIcons();
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  async function loadInitialStatus() {
    try {
      const resp = await fetch('/api/document-analyzer/status', {
        headers: { 'Accept': 'application/json' }
      });
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.success && data.has_document) {
        activeDocument = data.document;
        chatHistory = data.history || [];
      } else {
        activeDocument = null;
        chatHistory = [];
      }
    } catch (err) {
      console.warn('Could not load Document Analyzer status:', err);
    } finally {
      renderDocumentPanel();
      renderChatWindow();
    }
  }

  async function uploadFile(file) {
    if (!file || isUploading) return;

    const lower = (file.name || '').toLowerCase();
    if (!lower.endsWith('.pdf') && !lower.endsWith('.docx') && !lower.endsWith('.txt')) {
      showUploadError('Unsupported file format. Please upload a PDF, DOCX, or TXT file.');
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      showUploadError('File exceeds maximum allowed size of 50 MB.');
      return;
    }

    showUploadError('');
    isUploading = true;
    renderDocumentPanel();

    const formData = new FormData();
    formData.append('file', file);
    formData.append('csrf_token', csrfToken);

    try {
      const resp = await fetch('/api/document-analyzer/upload', {
        method: 'POST',
        headers: {
          'X-CSRFToken': csrfToken
        },
        body: formData
      });
      const data = await resp.json();
      if (!resp.ok || !data.success) {
        showUploadError(data.error || 'Failed to upload and index document.');
      } else {
        activeDocument = data.document;
        chatHistory = [];
      }
    } catch (err) {
      showUploadError('Network error while uploading document. Please try again.');
    } finally {
      isUploading = false;
      fileInput.value = '';
      renderDocumentPanel();
      renderChatWindow();
    }
  }

  async function clearActiveDocument() {
    if (isUploading || isQuerying) return;
    showUploadError('');
    try {
      await fetch('/api/document-analyzer/clear', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': csrfToken
        },
        body: JSON.stringify({ csrf_token: csrfToken })
      });
    } catch (err) {
      console.warn('Error clearing document:', err);
    }
    activeDocument = null;
    chatHistory = [];
    renderDocumentPanel();
    renderChatWindow();
  }

  async function sendQuestion(questionText) {
    const q = (questionText || '').trim();
    if (!q || !activeDocument || isQuerying || isUploading) return;

    const priorHistory = chatHistory
      .slice(-6)
      .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && m.content)
      .map((m) => ({
        role: m.role,
        content: String(m.content).slice(0, 2200)
      }));

    chatHistory.push({ role: 'user', content: q });
    chatInput.value = '';
    chatInput.style.height = 'auto';
    isQuerying = true;
    updateControlsState();
    renderChatWindow();

    try {
      const resp = await fetch('/api/document-analyzer/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': csrfToken
        },
        body: JSON.stringify({
          question: q,
          document_id: activeDocument.document_id,
          chat_history: priorHistory,
          csrf_token: csrfToken
        })
      });
      const data = await resp.json();
      if (!resp.ok || !data.success) {
        chatHistory.push({
          role: 'assistant',
          content: data.error || 'Unable to answer your question at this moment.'
        });
      } else {
        chatHistory.push({
          role: 'assistant',
          content: data.answer,
          sources: data.sources || []
        });
      }
    } catch (err) {
      chatHistory.push({
        role: 'assistant',
        content: 'Network error while retrieving document answer. Please try again.'
      });
    } finally {
      isQuerying = false;
      updateControlsState();
      renderChatWindow();
      chatInput.focus();
    }
  }

  // Event listeners
  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
  });
  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('drag-over');
  });
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      uploadFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) {
      uploadFile(fileInput.files[0]);
    }
  });

  replaceDocBtn.addEventListener('click', () => fileInput.click());
  clearDocBtn.addEventListener('click', clearActiveDocument);

  chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    sendQuestion(chatInput.value);
  });

  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendQuestion(chatInput.value);
    }
  });

  chatInput.addEventListener('input', () => {
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 130) + 'px';
  });

  loadInitialStatus();
})();
