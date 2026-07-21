#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

#include <fftw3.h>
#include <opencv2/opencv.hpp>
#include <portaudio.h>

namespace {

constexpr int kSampleRate = 48000;
constexpr int kChannels = 1;
constexpr int kFramesPerBuffer = 1024;
constexpr int kFftBins = (kFramesPerBuffer / 2) + 1;
constexpr int kAudioQueueSize = 256;
constexpr int kBandQueueSize = 256;
constexpr int kTargetFps = 60;

struct AudioFrame {
    std::array<float, kFramesPerBuffer> samples{};
    uint64_t sequence = 0;
};

struct FrequencyBands {
    float low = 0.0f;
    float mid = 0.0f;
    float high = 0.0f;
    uint64_t sequence = 0;
};

template <typename T, size_t Capacity>
class SpscRingBuffer {
public:
    bool tryPush(const T& item) {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = increment(head);
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        buffer_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool tryPop(T& item) {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        item = buffer_[tail];
        tail_.store(increment(tail), std::memory_order_release);
        return true;
    }

private:
    static constexpr size_t increment(size_t index) {
        return (index + 1) % Capacity;
    }

    std::array<T, Capacity> buffer_{};
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
};

struct SharedState {
    SpscRingBuffer<AudioFrame, kAudioQueueSize> audioQueue;
    SpscRingBuffer<FrequencyBands, kBandQueueSize> bandQueue;
    std::atomic<bool> running{true};
    std::atomic<uint64_t> droppedAudioFrames{0};
};

struct AudioCallbackContext {
    SharedState* shared = nullptr;
    uint64_t sequence = 0;
};

float averageMagnitude(const fftwf_complex* bins, int startBin, int endBin) {
    const int clampedStart = std::max(startBin, 0);
    const int clampedEnd = std::min(endBin, kFftBins - 1);
    if (clampedEnd < clampedStart) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (int i = clampedStart; i <= clampedEnd; ++i) {
        const float re = bins[i][0];
        const float im = bins[i][1];
        sum += std::sqrt((re * re) + (im * im));
    }

    return sum / static_cast<float>((clampedEnd - clampedStart) + 1);
}

int audioCallback(const void* inputBuffer,
                  void* /*outputBuffer*/,
                  unsigned long framesPerBuffer,
                  const PaStreamCallbackTimeInfo* /*timeInfo*/,
                  PaStreamCallbackFlags /*statusFlags*/,
                  void* userData) {
    auto* context = static_cast<AudioCallbackContext*>(userData);
    if (context == nullptr || context->shared == nullptr || !context->shared->running.load(std::memory_order_relaxed)) {
        return paComplete;
    }

    AudioFrame frame;
    frame.sequence = context->sequence++;

    const auto* input = static_cast<const float*>(inputBuffer);
    if (input == nullptr) {
        frame.samples.fill(0.0f);
    } else {
        const unsigned long copyCount = std::min<unsigned long>(framesPerBuffer, kFramesPerBuffer);
        std::memcpy(frame.samples.data(), input, copyCount * sizeof(float));
        if (copyCount < kFramesPerBuffer) {
            std::memset(frame.samples.data() + copyCount, 0, (kFramesPerBuffer - copyCount) * sizeof(float));
        }
    }

    if (!context->shared->audioQueue.tryPush(frame)) {
        context->shared->droppedAudioFrames.fetch_add(1, std::memory_order_relaxed);
    }

    return paContinue;
}

class AudioProcessor {
public:
    AudioProcessor() {
        fftInput_ = static_cast<float*>(fftwf_malloc(sizeof(float) * kFramesPerBuffer));
        fftOutput_ = static_cast<fftwf_complex*>(fftwf_malloc(sizeof(fftwf_complex) * kFftBins));

        if (fftInput_ == nullptr || fftOutput_ == nullptr) {
            throw std::runtime_error("Unable to allocate FFT buffers");
        }

        plan_ = fftwf_plan_dft_r2c_1d(kFramesPerBuffer, fftInput_, fftOutput_, FFTW_MEASURE);
        if (plan_ == nullptr) {
            throw std::runtime_error("Unable to create FFT plan");
        }
    }

    ~AudioProcessor() {
        if (plan_ != nullptr) {
            fftwf_destroy_plan(plan_);
        }
        if (fftOutput_ != nullptr) {
            fftwf_free(fftOutput_);
        }
        if (fftInput_ != nullptr) {
            fftwf_free(fftInput_);
        }
    }

    FrequencyBands process(const AudioFrame& frame) {
        std::memcpy(fftInput_, frame.samples.data(), sizeof(float) * kFramesPerBuffer);
        fftwf_execute(plan_);

        const float hzPerBin = static_cast<float>(kSampleRate) / static_cast<float>(kFramesPerBuffer);
        const int lowEnd = static_cast<int>(250.0f / hzPerBin);
        const int midEnd = static_cast<int>(4000.0f / hzPerBin);

        FrequencyBands bands;
        bands.sequence = frame.sequence;
        bands.low = averageMagnitude(fftOutput_, 1, lowEnd);
        bands.mid = averageMagnitude(fftOutput_, lowEnd + 1, midEnd);
        bands.high = averageMagnitude(fftOutput_, midEnd + 1, kFftBins - 1);
        return bands;
    }

private:
    float* fftInput_ = nullptr;
    fftwf_complex* fftOutput_ = nullptr;
    fftwf_plan plan_ = nullptr;
};

void processingLoop(SharedState& shared) {
    AudioProcessor processor;
    AudioFrame frame;

    while (shared.running.load(std::memory_order_relaxed)) {
        if (!shared.audioQueue.tryPop(frame)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        const FrequencyBands bands = processor.process(frame);
        (void)shared.bandQueue.tryPush(bands);
    }
}

void videoLoop(SharedState& shared) {
    cv::VideoCapture camera(0, cv::CAP_ANY);
    if (!camera.isOpened()) {
        std::cerr << "Unable to open webcam" << std::endl;
        shared.running.store(false, std::memory_order_relaxed);
        return;
    }

    camera.set(cv::CAP_PROP_FPS, kTargetFps);

    cv::Mat frame;
    if (!camera.read(frame) || frame.empty()) {
        std::cerr << "Unable to read initial webcam frame" << std::endl;
        shared.running.store(false, std::memory_order_relaxed);
        return;
    }

    cv::Mat blurred(frame.rows, frame.cols, frame.type());
    cv::Mat gray(frame.rows, frame.cols, CV_8UC1);
    cv::Mat edges(frame.rows, frame.cols, CV_8UC1);
    cv::Mat edgesColor(frame.rows, frame.cols, frame.type());
    cv::Mat output(frame.rows, frame.cols, frame.type());
    cv::Mat red(frame.rows, frame.cols, CV_8UC1);
    cv::Mat shiftedRed(frame.rows, frame.cols, CV_8UC1);

    FrequencyBands latestBands;

    cv::namedWindow("Synthesizer", cv::WINDOW_AUTOSIZE);

    while (shared.running.load(std::memory_order_relaxed)) {
        if (!camera.read(frame) || frame.empty()) {
            continue;
        }

        FrequencyBands pending;
        while (shared.bandQueue.tryPop(pending)) {
            latestBands = pending;
        }

        int blurKernel = 1 + (static_cast<int>(latestBands.low / 15.0f) * 2);
        blurKernel = std::clamp(blurKernel, 1, 31);
        if ((blurKernel % 2) == 0) {
            ++blurKernel;
        }

        const double cannyLow = std::clamp(30.0 + (latestBands.mid * 0.15), 30.0, 220.0);
        const double cannyHigh = std::clamp(cannyLow * 2.0, 60.0, 255.0);
        const int channelShift = std::clamp(static_cast<int>(latestBands.high / 40.0f), 0, 30);

        cv::GaussianBlur(frame, blurred, cv::Size(blurKernel, blurKernel), 0.0, 0.0, cv::BORDER_DEFAULT);
        cv::cvtColor(blurred, gray, cv::COLOR_BGR2GRAY);
        cv::Canny(gray, edges, cannyLow, cannyHigh);
        cv::cvtColor(edges, edgesColor, cv::COLOR_GRAY2BGR);
        cv::addWeighted(blurred, 1.0, edgesColor, 0.35, 0.0, output);

        cv::extractChannel(output, red, 2);
        shiftedRed.setTo(0);
        if (channelShift > 0 && channelShift < output.cols) {
            red.colRange(0, output.cols - channelShift).copyTo(shiftedRed.colRange(channelShift, output.cols));
        } else {
            red.copyTo(shiftedRed);
        }
        cv::insertChannel(shiftedRed, output, 2);

        cv::imshow("Synthesizer", output);
        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') {
            shared.running.store(false, std::memory_order_relaxed);
            break;
        }
    }

    cv::destroyWindow("Synthesizer");
}

}  // namespace

int main() {
    SharedState shared;
    AudioCallbackContext audioContext{.shared = &shared, .sequence = 0};

    PaError paError = Pa_Initialize();
    if (paError != paNoError) {
        std::cerr << "PortAudio init failed: " << Pa_GetErrorText(paError) << std::endl;
        return 1;
    }

    PaStreamParameters inputParameters{};
    inputParameters.device = Pa_GetDefaultInputDevice();
    if (inputParameters.device == paNoDevice) {
        std::cerr << "No audio input device available" << std::endl;
        Pa_Terminate();
        return 1;
    }

    const PaDeviceInfo* deviceInfo = Pa_GetDeviceInfo(inputParameters.device);
    inputParameters.channelCount = kChannels;
    inputParameters.sampleFormat = paFloat32;
    inputParameters.suggestedLatency = deviceInfo != nullptr ? deviceInfo->defaultLowInputLatency : 0.0;
    inputParameters.hostApiSpecificStreamInfo = nullptr;

    PaStream* stream = nullptr;
    paError = Pa_OpenStream(&stream,
                            &inputParameters,
                            nullptr,
                            kSampleRate,
                            kFramesPerBuffer,
                            paClipOff,
                            audioCallback,
                            &audioContext);
    if (paError != paNoError) {
        std::cerr << "PortAudio stream open failed: " << Pa_GetErrorText(paError) << std::endl;
        Pa_Terminate();
        return 1;
    }

    paError = Pa_StartStream(stream);
    if (paError != paNoError) {
        std::cerr << "PortAudio stream start failed: " << Pa_GetErrorText(paError) << std::endl;
        Pa_CloseStream(stream);
        Pa_Terminate();
        return 1;
    }

    std::thread processorThread([&shared]() {
        try {
            processingLoop(shared);
        } catch (const std::exception& ex) {
            std::cerr << "Processing thread failure: " << ex.what() << std::endl;
            shared.running.store(false, std::memory_order_relaxed);
        }
    });

    std::thread webcamThread([&shared]() {
        try {
            videoLoop(shared);
        } catch (const std::exception& ex) {
            std::cerr << "Video thread failure: " << ex.what() << std::endl;
            shared.running.store(false, std::memory_order_relaxed);
        }
    });

    webcamThread.join();
    shared.running.store(false, std::memory_order_relaxed);
    processorThread.join();

    if (Pa_IsStreamActive(stream) == 1) {
        Pa_StopStream(stream);
    }
    Pa_CloseStream(stream);
    Pa_Terminate();

    const uint64_t dropped = shared.droppedAudioFrames.load(std::memory_order_relaxed);
    if (dropped > 0) {
        std::cerr << "Dropped audio frames: " << dropped << std::endl;
    }

    return 0;
}
