import { TextChunk } from './types';

export async function generateEmbedding(
  text: string,
  baseUrl: string,
  model: string
): Promise<number[]> {
  const response = await fetch(`${baseUrl}/api/embeddings`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      prompt: text,
    }),
  });
  
  if (!response.ok) {
    const errorText = await response.text().catch(() => '<failed to read error body>');

    // Detect Ollama memory error and attempt fallback to smaller nomic model if applicable
    if (response.status >= 500 && /requires more system memory/i.test(errorText) && /nomic-embed-text/i.test(model)) {
      const baseModel = model.split(':')[0];
      const fallbackModel = `${baseModel}:v1.5`;
      try {
        console.warn(`Embedding model ${model} failed due to memory. Retrying with fallback model ${fallbackModel}.`);
        const retryResp = await fetch(`${baseUrl}/api/embeddings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: fallbackModel, prompt: text }),
        });

        if (retryResp.ok) {
          const data = await retryResp.json();
          // Optionally update telemetry or inform caller via console
          console.info(`Embedding succeeded with fallback model ${fallbackModel}`);
          return data.embedding;
        }

        const retryBody = await retryResp.text().catch(() => '<failed to read retry body>');
        throw new Error(`Fallback embedding failed: ${retryResp.status} ${retryResp.statusText} - ${retryBody}`);
      } catch (retryErr) {
        throw new Error(`Failed to generate embedding (original): ${errorText}. Fallback attempt failed: ${retryErr instanceof Error ? retryErr.message : String(retryErr)}`);
      }
    }

    throw new Error(`Failed to generate embedding: ${errorText}`);
  }
  
  const data = await response.json();
  return data.embedding;
}

export async function generateEmbeddings(
  chunks: TextChunk[],
  baseUrl: string,
  model: string,
  onProgress?: (current: number, total: number) => void
): Promise<TextChunk[]> {
  const embeddedChunks: TextChunk[] = [];
  
  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    
    try {
      const embedding = await generateEmbedding(chunk.content, baseUrl, model);
      embeddedChunks.push({
        ...chunk,
        embedding,
      });
      
      if (onProgress) {
        onProgress(i + 1, chunks.length);
      }
    } catch (error) {
      console.error(`Failed to embed chunk ${chunk.id}:`, error);
      // Continue with other chunks
      embeddedChunks.push(chunk);
    }
  }
  
  return embeddedChunks;
}

export async function embedQuery(
  query: string,
  baseUrl: string,
  model: string
): Promise<number[]> {
  return generateEmbedding(query, baseUrl, model);
}
