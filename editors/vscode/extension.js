const path = require('path');
const { spawn } = require('child_process');
const vscode = require('vscode');

let lspProcess = null;
let requestId = 1;
const pending = new Map();
let diagnosticCollection = null;

function sendMessage(payload) {
  if (!lspProcess || lspProcess.killed) return;
  const json = JSON.stringify(payload);
  const bytes = Buffer.byteLength(json, 'utf8');
  lspProcess.stdin.write(`Content-Length: ${bytes}\r\n\r\n${json}`);
}

function sendRequest(method, params) {
  const id = requestId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    sendMessage({ jsonrpc: '2.0', id, method, params });
    setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        reject(new Error(`LSP timeout: ${method}`));
      }
    }, 5000);
  });
}

function handleStream(chunk) {
  handleStream.buf = Buffer.concat([handleStream.buf || Buffer.alloc(0), chunk]);
  while (true) {
    const sep = handleStream.buf.indexOf('\r\n\r\n');
    if (sep === -1) break;
    const header = handleStream.buf.slice(0, sep).toString('ascii');
    const match = /Content-Length:\s*(\d+)/i.exec(header);
    if (!match) {
      handleStream.buf = handleStream.buf.slice(sep + 4);
      continue;
    }
    const len = Number(match[1]);
    const total = sep + 4 + len;
    if (handleStream.buf.length < total) break;
    const body = handleStream.buf.slice(sep + 4, total).toString('utf8');
    handleStream.buf = handleStream.buf.slice(total);
    try {
      const msg = JSON.parse(body);
      if (msg.id !== undefined && pending.has(msg.id)) {
        const { resolve, reject } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || 'LSP error'));
        else resolve(msg.result);
      } else if (msg.method === 'textDocument/publishDiagnostics' && diagnosticCollection) {
        const uri = vscode.Uri.parse(msg.params.uri);
        const diags = (msg.params.diagnostics || []).map((d) => {
          const range = new vscode.Range(
            d.range.start.line,
            d.range.start.character,
            d.range.end.line,
            d.range.end.character,
          );
          return new vscode.Diagnostic(range, d.message, vscode.DiagnosticSeverity.Error);
        });
        diagnosticCollection.set(uri, diags);
      }
    } catch {
      // Ignore malformed frame
    }
  }
}

function activate(context) {
  diagnosticCollection = vscode.languages.createDiagnosticCollection('kyn');
  context.subscriptions.push(diagnosticCollection);

  const root = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
  const configured = vscode.workspace.getConfiguration('kyn').get('enginePath') || 'engine/cli.mjs';
  const cliPath = path.isAbsolute(configured) ? configured : path.join(root, configured);

  lspProcess = spawn('node', [cliPath, 'lsp'], { cwd: root, stdio: ['pipe', 'pipe', 'pipe'] });
  lspProcess.stdout.on('data', handleStream);
  lspProcess.on('error', () => { lspProcess = null; });

  sendRequest('initialize', {
    processId: process.pid,
    rootUri: vscode.Uri.file(root).toString(),
    capabilities: {},
  }).then(() => sendMessage({ jsonrpc: '2.0', method: 'initialized', params: {} }))
    .catch(() => {});

  const syncDoc = (doc) => {
    if (doc.languageId !== 'kyn') return;
    sendMessage({
      jsonrpc: '2.0',
      method: 'textDocument/didOpen',
      params: { textDocument: { uri: doc.uri.toString(), languageId: 'kyn', version: doc.version, text: doc.getText() } },
    });
  };

  vscode.workspace.textDocuments.forEach(syncDoc);
  context.subscriptions.push(
    vscode.workspace.onDidOpenTextDocument(syncDoc),
    vscode.workspace.onDidChangeTextDocument((e) => {
      if (e.document.languageId !== 'kyn') return;
      sendMessage({
        jsonrpc: '2.0',
        method: 'textDocument/didChange',
        params: {
          textDocument: { uri: e.document.uri.toString(), version: e.document.version },
          contentChanges: [{ text: e.document.getText() }],
        },
      });
    }),
    vscode.languages.registerCompletionItemProvider('kyn', {
      async provideCompletionItems(doc, pos) {
        const items = await sendRequest('textDocument/completion', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character },
        });
        return (items?.items || items || []).map((it) => new vscode.CompletionItem(it.label));
      },
    }),
    vscode.languages.registerHoverProvider('kyn', {
      async provideHover(doc, pos) {
        const res = await sendRequest('textDocument/hover', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character },
        });
        return res?.contents ? new vscode.Hover(res.contents.value || res.contents) : null;
      },
    }),
    vscode.languages.registerDefinitionProvider('kyn', {
      async provideDefinition(doc, pos) {
        const loc = await sendRequest('textDocument/definition', {
          textDocument: { uri: doc.uri.toString() },
          position: { line: pos.line, character: pos.character },
        });
        const items = Array.isArray(loc) ? loc : (loc ? [loc] : []);
        const valid = items
          .filter((it) => it && it.range && it.uri)
          .map((it) => new vscode.Location(
            vscode.Uri.parse(it.uri),
            new vscode.Range(it.range.start.line, it.range.start.character, it.range.end.line, it.range.end.character),
          ));
        return valid.length ? valid : null;
      },
    }),
  );
}

function deactivate() {
  if (lspProcess && !lspProcess.killed) {
    const proc = lspProcess;
    sendMessage({ jsonrpc: '2.0', method: 'exit' });
    setTimeout(() => {
      if (!proc.killed) proc.kill();
    }, 50);
  }
}

module.exports = { activate, deactivate };
