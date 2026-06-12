// task_runner.hpp
//
// Copyright (c) 2026 FigmaFan
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
/// @file task_runner.hpp
/// @brief Header-only, single-threaded background task runner
///
/// Requires C++20 or later (`/std:c++20`, `-std=c++20`). Uses `std::jthread`,
/// `std::stop_token`, and stop-aware waits on `std::condition_variable_any`.
/// Standard library only; no external dependencies.
///
/// TaskRunner is a serial task queue backed by one worker thread. Producers on
/// any thread enqueue one-shot work; the worker executes tasks in FIFO order
/// (batched per wake) and can also run registered periodic callbacks on the
/// same thread.
///
/// Threading model:
/// - Enqueue via `submit`, `post`, or `add_periodic_task` from any thread
/// - One consumer drains the queue in batches (`set_max_batch`, default 64) and fires
///   due periodic tasks without additional threads
/// - User code must synchronize its own shared state; TaskRunner only locks its internal
///   queue and periodic-task list
///
/// Typical lifecycle:
/// @code
/// TaskRunner::instance().start(
///     [] { /* thread-local setup, e.g. attach to a runtime */ },
///     [] { /* thread-local teardown */ }
/// );
/// TaskRunner::instance().set_task_exception_handler([](const char* msg) { /* log */ });
/// TaskRunner::instance().post([] { /* one-shot work */ });
/// TaskRunner::instance().add_periodic_task(std::chrono::milliseconds(16), [] { /* tick */ });
/// TaskRunner::instance().shutdown();
/// @endcode
///
/// Guidelines:
/// - Prefer `post` for fire-and-forget work; use `post_future` / `submit_blocking` only
///   when a result is required — callers block until the worker finishes
/// - After `pause_accepting()` or during `shutdown()`, new submissions are rejected
///   (`submit` returns false; `submit_future` completes with an exception)
/// - `submit_blocking` from latency-sensitive threads (UI, audio, render) can cause
///   visible stalls; enqueue and consume results asynchronously when possible
/// - Use start/stop hooks for per-thread resources that must match the worker lifetime

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

/// Singleton background task runner. Access only through `instance()`; not copyable
class TaskRunner {
public:
	using VoidTask = std::function<void()>;
	using Hook	   = std::function<void()>;

	/// @return Process-wide TaskRunner instance (Meyers singleton)
	static TaskRunner& instance() noexcept {
		static TaskRunner runner;
		return runner;
	}

	/// Starts the worker thread if not already running
	/// @param on_thread_start Invoked once on the worker before processing tasks
	/// @param on_thread_stop  Invoked once on the worker after the run loop exits
	/// Idempotent: repeated calls while running are ignored
	void start(Hook on_thread_start = {}, Hook on_thread_stop = {}) {
		bool expected = false;
		if (!running_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
			return;
		}

		on_start_ = std::move(on_thread_start);
		on_stop_  = std::move(on_thread_stop);

		worker_ = std::jthread([this](std::stop_token st) { run(st); });
	}

	/// Stops the worker, drains with `draining_` set, clears the queue, and joins the thread
	/// Also invoked from the destructor. Safe to call multiple times
	void shutdown() noexcept {
		if (!running_.load(std::memory_order_acquire)) return;

		if (worker_.joinable()) {
			worker_.request_stop();
		}

		{
			std::scoped_lock lk(mutex_);
			draining_ = true;
		}
		cv_.notify_all();

		if (worker_.joinable()) {
			worker_.join();
		}

		{
			std::scoped_lock lk(mutex_);
			queue_.clear();
			draining_ = false;
		}
		running_.store(false, std::memory_order_release);
	}

	/// Rejects new submissions until shutdown clears `draining_`. Does not cancel in-flight work
	void pause_accepting() {
		std::scoped_lock lk(mutex_);
		draining_ = true;
	}

	/// Removes all queued (not yet started) one-shot tasks. Periodic tasks are unaffected
	void cancel_all() {
		std::scoped_lock lk(mutex_);
		queue_.clear();
	}

	/// Sets how many queued tasks the worker executes per wake (minimum 1)
	void set_max_batch(std::size_t n) {
		max_batch_ = (n == 0 ? 1 : n);
	}

	using TaskExceptionHandler = std::function<void(const char*)>;
	/// Optional callback for exceptions thrown by tasks or start/stop hooks (message only)
	void set_task_exception_handler(TaskExceptionHandler h) {
		task_exception_handler_ = std::move(h);
	}

	/// Enqueues a callable for the worker. @return false if task is empty, draining, or shut down
	bool submit(VoidTask task) {
		if (!task) return false;
		{
			std::scoped_lock lk(mutex_);
			if (draining_) return false;
			queue_.emplace_back(std::move(task));
		}
		cv_.notify_one();
		return true;
	}

	/// Runs @p f on the worker and returns a future for its result (or void)
	/// If submission is rejected, the returned future holds `std::runtime_error`
	template <class F>
	auto submit_future(F&& f)
		-> std::future<std::invoke_result_t<F&>>
	{
		using R = std::invoke_result_t<F&>;
		std::promise<R> prom;
		auto fut = prom.get_future();

		bool ok = submit([pf = std::move(prom), fn = std::forward<F>(f)]() mutable {
			try {
				if constexpr (std::is_void_v<R>) {
					std::invoke(fn);
					pf.set_value();
				}
				else {
					pf.set_value(std::invoke(fn));
				}
			}
			catch (...) {
				try { pf.set_exception(std::current_exception()); }
				catch (...) {}
			}
			});

		if (!ok) {
			std::promise<R> fail;
			auto ff = fail.get_future();
			try { throw std::runtime_error("TaskRunner: submit rejected"); }
			catch (...) { fail.set_exception(std::current_exception()); }
			return ff;
		}
		return fut;
	}

	/// Runs @p f on the worker and blocks the calling thread until it completes
	/// Avoid from latency-sensitive paths
	template <class F>
	auto submit_blocking(F&& f)
		-> std::invoke_result_t<F&>
	{
		using R = std::invoke_result_t<F&>;
		auto fut = submit_future(std::forward<F>(f));
		if constexpr (std::is_void_v<R>) {
			fut.get();
		}
		else {
			return fut.get();
		}
	}

	/// Fire-and-forget: captures @p fn and @p args and invokes them on the worker
	template <class Fn, class... Args>
	bool post(Fn&& fn, Args&&... args) {
		return submit([fn = std::forward<Fn>(fn), ... cap = std::forward<Args>(args)]() mutable {
			std::invoke(fn, std::move(cap)...);
		});
	}

	/// Like `post`, but returns a future for the invoke result of @p fn with @p args
	template <class Fn, class... Args>
	auto post_future(Fn&& fn, Args&&... args) {
		return submit_future([fn = std::forward<Fn>(fn), ... cap = std::forward<Args>(args)]() mutable
			-> std::invoke_result_t<Fn&, Args...>
		{
				return std::invoke(fn, std::move(cap)...);
		});
	}

	/// Registers a repeating task on the worker at @p period (steady clock)
	/// Tasks are copied into each batch when due; multiple periodic entries are allowed
	void add_periodic_task(std::chrono::milliseconds period, VoidTask task) {
		if (!task) return;
		std::scoped_lock lk(mutex_);
		periodic_.push_back(PeriodicTask{
			.period = period,
			.next_fire = Clock::now() + period,
			.task = std::move(task)
		});
		cv_.notify_all();
	}

private:
	using Clock = std::chrono::steady_clock;

	struct PeriodicTask {
		std::chrono::milliseconds period;
		Clock::time_point next_fire;
		VoidTask task;
	};

	TaskRunner() = default;
	~TaskRunner() { shutdown(); }

	TaskRunner(const TaskRunner&) = delete;
	TaskRunner& operator=(const TaskRunner&) = delete;

	void run(std::stop_token st) {
		if (on_start_) {
			try { on_start_(); }
			catch (const std::exception& e) {
				if (task_exception_handler_) {
					try { task_exception_handler_(e.what()); }
					catch (...) {}
				}
			}
			catch (...) {
				if (task_exception_handler_) {
					try { task_exception_handler_("TaskRunner on_start_: unknown exception"); }
					catch (...) {}
				}
			}
		}

		std::vector<VoidTask> batch;
		batch.reserve(max_batch_);

		while (!st.stop_requested()) {
			batch.clear();
			Clock::time_point next_deadline{};

			{
				std::unique_lock lk(mutex_);

				bool has_periodic = !periodic_.empty();
				if (has_periodic) {
					next_deadline = periodic_.front().next_fire;
					for (auto& p : periodic_) {
						if (p.next_fire < next_deadline) {
							next_deadline = p.next_fire;
						}
					}
				}

				if (queue_.empty()) {
					if (has_periodic) {
						cv_.wait_until(
							lk,
							st,
							next_deadline,
							[this, &st] {
								return st.stop_requested() || !queue_.empty();
							});
					} else {
						cv_.wait(
							lk,
							st,
							[this, &st] {
								return st.stop_requested() || !queue_.empty();
							});
					}
				}

				if (st.stop_requested()) {
					break;
				}

				const std::size_t take = (std::min)(max_batch_, queue_.size());
				for (std::size_t i = 0; i < take; ++i) {
					batch.emplace_back(std::move(queue_.front()));
					queue_.pop_front();
				}

				if (has_periodic) {
					const auto now = Clock::now();
					for (auto& p : periodic_) {
						if (now >= p.next_fire) {
							if (p.task) {
								batch.emplace_back(p.task);
							}
							p.next_fire = now + p.period;
						}
					}
				}
			}

			for (auto& t : batch) {
				if (!t) continue;
				try {
					t();
				}
				catch (const std::exception& e) {
					if (task_exception_handler_) {
						try { task_exception_handler_(e.what()); }
						catch (...) {}
					}
				}
				catch (...) {
					if (task_exception_handler_) {
						try { task_exception_handler_("unknown exception"); }
						catch (...) {}
					}
				}
				if (st.stop_requested()) break;
			}
		}

		{
			std::scoped_lock lk(mutex_);
			queue_.clear();
		}

		if (on_stop_) {
			try { on_stop_(); }
			catch (const std::exception& e) {
				if (task_exception_handler_) {
					try { task_exception_handler_(e.what()); }
					catch (...) {}
				}
			}
			catch (...) {
				if (task_exception_handler_) {
					try { task_exception_handler_("TaskRunner on_stop_: unknown exception"); }
					catch (...) {}
				}
			}
		}
	}

	std::jthread worker_;
	std::mutex mutex_;
	std::condition_variable_any cv_;
	std::deque<VoidTask> queue_;
	std::atomic<bool> running_{ false };
	bool draining_{ false };
	std::size_t max_batch_{ 64 };

	Hook on_start_{};
	Hook on_stop_{};
	TaskExceptionHandler task_exception_handler_{};

	std::vector<PeriodicTask> periodic_{};

};
