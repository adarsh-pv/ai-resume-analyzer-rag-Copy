import type { ChatMessage, CitedChunk } from "../types/api";

export interface PartitionedCitations {
  retrievedChunks: CitedChunk[];
  referencedChunks: CitedChunk[];
  contextOnlyChunks: CitedChunk[];
  citationsVerified: boolean;
  statusNote: string | null;
}

const DEFAULT_UNVERIFIED_NOTE =
  "Retrieved chunks were supplied as prompt context; explicit references matched chunk or excerpt markers in the answer. Claims are not semantically verified.";

function isExplicitlyReferenced(chunk: CitedChunk): boolean {
  return (
    chunk.referenced_in_answer === true ||
    chunk.citation_status === "explicitly_referenced"
  );
}

/**
 * Partition message citations into chunks explicitly referenced in the answer
 * versus chunks supplied only as retrieval context, safely handling legacy payloads
 * where newer citation fields may be absent.
 */
export function partitionMessageCitations(msg: ChatMessage): PartitionedCitations {
  const retrievedChunks: CitedChunk[] = Array.isArray(msg.retrieved_chunks)
    ? msg.retrieved_chunks
    : Array.isArray(msg.cited_chunks)
    ? msg.cited_chunks
    : [];

  const referencedChunks: CitedChunk[] = Array.isArray(msg.referenced_chunks)
    ? msg.referenced_chunks
    : retrievedChunks.filter(isExplicitlyReferenced);

  const referencedIds = new Set(referencedChunks.map((chunk) => chunk.chunk_id));
  const contextOnlyChunks = retrievedChunks.filter(
    (chunk) => !referencedIds.has(chunk.chunk_id)
  );

  const citationsVerified = msg.citations_verified === true;
  const statusNote =
    typeof msg.citation_status_note === "string" && msg.citation_status_note.trim()
      ? msg.citation_status_note
      : retrievedChunks.length > 0 && !citationsVerified
      ? DEFAULT_UNVERIFIED_NOTE
      : null;

  return {
    retrievedChunks,
    referencedChunks,
    contextOnlyChunks,
    citationsVerified,
    statusNote,
  };
}
