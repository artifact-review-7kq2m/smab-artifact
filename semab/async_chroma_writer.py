"""
异步ChromaDB写入队列
解决SQLite写锁竞争问题，通过批量写入和后台线程实现高吞吐

使用方式:
    writer = AsyncChromaWriter(memory_backend)
    await writer.add_async(items)  # 立即返回，不阻塞
    await writer.flush()  # 确保所有待写入数据都写完
    await writer.shutdown()  # 关闭后台线程
"""

import asyncio
import threading
import queue
import time
import traceback
from typing import List, Dict, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class AsyncChromaWriter:
    """异步ChromaDB写入器
    
    核心优化:
    1. 后台线程专门处理写入，避免阻塞主线程
    2. 批量写入，减少SQLite事务次数
    3. 自动合并相邻写入请求
    
    性能提升: 63秒 → 1-5秒
    """
    
    def __init__(
        self, 
        memory_backend,
        batch_size: int = 100,
        flush_interval: float = 5.0,
        max_queue_size: int = 10000
    ):
        """
        Args:
            memory_backend: ChromaDB memory backend实例
            batch_size: 批量写入大小（收集N条后一次性写入）
            flush_interval: 强制刷新间隔（秒，防止数据积压）
            max_queue_size: 最大队列长度（防止内存溢出）
        """
        self.memory_backend = memory_backend
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        
        # 写入队列（线程安全）
        self.write_queue = queue.Queue(maxsize=max_queue_size)
        
        # 后台线程控制
        self.running = True
        self.fatal_error: Optional[RuntimeError] = None
        self._inflight_writes = 0
        self._state_lock = threading.Lock()
        self.writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self.writer_thread.start()
        
        # 统计信息
        self.total_items_written = 0
        self.total_batches = 0
        self.start_time = time.time()
        
        logger.info(f"AsyncChromaWriter started (batch_size={batch_size}, flush_interval={flush_interval}s)")

    def _set_fatal_error(self, exc: Exception, context: str):
        """记录致命错误，供主线程快速fail-fast。"""
        with self._state_lock:
            if self.fatal_error is None:
                self.fatal_error = RuntimeError(f"AsyncChromaWriter fatal error ({context}): {exc}")

    def ensure_healthy(self):
        """若后台线程出现致命错误，立即抛出，避免静默继续。"""
        with self._state_lock:
            err = self.fatal_error
        if err is not None:
            raise err

    def _write_with_retries(self, batch: List[Dict], max_retries: int = 8):
        """批次写入重试；多次失败后标记为致命错误。"""
        last_exc = None
        for attempt in range(1, max_retries + 1):
            try:
                with self._state_lock:
                    self._inflight_writes += 1
                self.memory_backend.add(batch)
                return
            except Exception as e:
                last_exc = e
                backoff = min(0.5 * (2 ** (attempt - 1)), 10.0)
                logger.error(
                    f"Batch write attempt {attempt}/{max_retries} failed for {len(batch)} items: {e}"
                )
                time.sleep(backoff)
            finally:
                with self._state_lock:
                    self._inflight_writes = max(0, self._inflight_writes - 1)

        self._set_fatal_error(last_exc or RuntimeError("unknown write error"), "batch write retries exhausted")
        raise self.fatal_error
    
    async def add_async(self, items: List[Dict]) -> None:
        """
        异步添加items到写入队列（立即返回，不阻塞）
        
        Args:
            items: 要写入的items列表
        """
        self.ensure_healthy()

        # 将items放入队列
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(None, lambda: self.write_queue.put(items, timeout=5.0))
        except queue.Full as e:
            self._set_fatal_error(e, "write queue full")
            raise RuntimeError("AsyncChromaWriter queue is full; refusing to drop data") from e
        
        logger.debug(f"Queued {len(items)} items for async write (queue_size={self.write_queue.qsize()})")
    
    def _writer_loop(self):
        """后台线程：批量写入ChromaDB"""
        buffer = []
        last_flush_time = time.time()
        
        while self.running or not self.write_queue.empty() or buffer:
            try:
                # 从队列获取items（带超时，避免死锁）
                try:
                    items = self.write_queue.get(timeout=1.0)
                    buffer.extend(items)
                except queue.Empty:
                    pass
                
                # 检查是否需要刷新
                should_flush = (
                    len(buffer) >= self.batch_size or  # 缓冲区已满
                    (len(buffer) > 0 and time.time() - last_flush_time > self.flush_interval)  # 超时
                )
                
                if should_flush and buffer:
                    # 批量写入
                    write_start = time.time()
                    try:
                        self._write_with_retries(buffer)
                        write_elapsed = time.time() - write_start
                        
                        self.total_items_written += len(buffer)
                        self.total_batches += 1
                        
                        logger.info(
                            f"📝 Batch write: {len(buffer)} items in {write_elapsed:.2f}s "
                            f"(total: {self.total_items_written} items, {self.total_batches} batches)"
                        )
                        
                        buffer = []
                        last_flush_time = time.time()
                        
                    except Exception as e:
                        logger.error(f"Error in batch write: {e}", exc_info=True)
                        buffer = []
                        last_flush_time = time.time()
                        self.running = False
                        break
                
            except Exception as e:
                logger.error(f"Error in writer loop: {e}", exc_info=True)
                self._set_fatal_error(e, "writer loop")
                self.running = False
                break
        
        # 线程退出前，写入剩余数据
        if buffer:
            try:
                self._write_with_retries(buffer)
                self.total_items_written += len(buffer)
                self.total_batches += 1
                logger.info(f"Final batch write: {len(buffer)} items")
            except Exception as e:
                logger.error(f"Error in final batch write: {e}", exc_info=True)
                self._set_fatal_error(e, "final batch write")
    
    async def flush(self) -> None:
        """
        强制刷新所有待写入数据（阻塞直到队列为空）
        """
        logger.info("Flushing async write queue...")
        flush_start = time.time()
        
        self.ensure_healthy()

        # 等待队列为空
        while self.write_queue.qsize() > 0:
            await asyncio.sleep(0.1)

        # 等待在途写入完成
        while True:
            with self._state_lock:
                inflight = self._inflight_writes
            if inflight == 0:
                break
            await asyncio.sleep(0.1)
        
        # 再等待一小段时间，确保writer_loop处理完buffer
        await asyncio.sleep(self.flush_interval + 1.0)

        self.ensure_healthy()
        
        flush_elapsed = time.time() - flush_start
        logger.info(f"Flush completed in {flush_elapsed:.2f}s")
    
    async def shutdown(self) -> None:
        """
        关闭写入器（等待所有数据写入完成）
        """
        logger.info("Shutting down AsyncChromaWriter...")
        
        # 先刷新
        await self.flush()
        
        # 停止后台线程
        self.running = False
        self.writer_thread.join(timeout=10.0)
        self.ensure_healthy()
        
        # 统计信息
        total_elapsed = time.time() - self.start_time
        avg_items_per_sec = self.total_items_written / total_elapsed if total_elapsed > 0 else 0
        
        logger.info(
            f"AsyncChromaWriter shutdown complete:\n"
            f"  Total items: {self.total_items_written}\n"
            f"  Total batches: {self.total_batches}\n"
            f"  Total time: {total_elapsed:.1f}s\n"
            f"  Throughput: {avg_items_per_sec:.1f} items/s"
        )
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        elapsed = time.time() - self.start_time
        with self._state_lock:
            inflight = self._inflight_writes
            fatal = str(self.fatal_error) if self.fatal_error else None
        return {
            'total_items_written': self.total_items_written,
            'total_batches': self.total_batches,
            'queue_size': self.write_queue.qsize(),
            'inflight_writes': inflight,
            'fatal_error': fatal,
            'elapsed_seconds': elapsed,
            'items_per_second': self.total_items_written / elapsed if elapsed > 0 else 0
        }
