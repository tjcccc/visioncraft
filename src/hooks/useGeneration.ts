import { useCallback, useState } from "react";
import { saveCurrentPrompt } from "../api";
import type { AppSettings, GenerationRequest, ImageBackground, ImageOutputFormat, ReferenceImageInput } from "../types";
import { getProviderControlConfig, settingsPlatformForProvider, supportsGifOutput, supportsImageBackground, supportsLayeredOutput } from "../models/imageProviders";
import type { ImageProviderId } from "../models/imageProviders";
import { isSupportedImagePath, pathToReferenceImage } from "../utils/referenceImages";
import type { EnqueueGenerationTask } from "./useGenerationQueue";

type ReferenceImagesByProvider = Record<ImageProviderId, ReferenceImageInput[]>;
type GenerationOptionsByProvider = Record<ImageProviderId, GenerationOptionState>;
type GenerationOptionState = {
  batchCount: number;
  aspectRatio: string;
  imageSize: string;
  temperature: number;
  topP: number;
  quality: string;
  thinkingLevel: string;
  background?: ImageBackground;
  unlimited: boolean;
};

const EMPTY_REFERENCE_IMAGES: ReferenceImagesByProvider = {
  "nano-banana": [],
  "gpt-image": [],
  "grok-imagine": [],
  experimental: [],
};

const DEFAULT_GENERATION_OPTIONS: GenerationOptionsByProvider = {
  "nano-banana": {
    batchCount: 1,
    aspectRatio: "1:1",
    imageSize: "2K",
    temperature: -1,
    topP: 0.95,
    quality: "",
    thinkingLevel: "",
    unlimited: false,
  },
  "gpt-image": {
    batchCount: 1,
    aspectRatio: "auto",
    imageSize: "auto",
    temperature: -1,
    topP: 0.95,
    quality: "auto",
    thinkingLevel: "",
    unlimited: false,
  },
  "grok-imagine": {
    batchCount: 1,
    aspectRatio: "auto",
    imageSize: "1k",
    temperature: -1,
    topP: 0.95,
    quality: "medium",
    thinkingLevel: "",
    unlimited: false,
  },
  experimental: {
    batchCount: 1,
    aspectRatio: "auto",
    imageSize: "",
    temperature: -1,
    topP: 0.95,
    quality: "",
    thinkingLevel: "",
    unlimited: false,
  },
};

export function useGeneration({
  enqueueTask,
  getPrompt,
  getPromptSnapshot,
  settings,
}: {
  enqueueTask: EnqueueGenerationTask;
  getPrompt: () => Promise<string> | string;
  getPromptSnapshot: () => string;
  settings: AppSettings | null;
}) {
  const [optionsByProvider, setOptionsByProvider] =
    useState<GenerationOptionsByProvider>(DEFAULT_GENERATION_OPTIONS);
  const [referenceImagesByProvider, setReferenceImagesByProvider] =
    useState<ReferenceImagesByProvider>(EMPTY_REFERENCE_IMAGES);
  const [selectedOutputFormat, setSelectedOutputFormat] = useState<ImageOutputFormat>("png");
  const activeProvider = settings?.defaultProvider ?? "nano-banana";
  const activeOptions = optionsByProvider[activeProvider];
  const background = activeOptions.background ?? "auto";
  const activePlatform = settings && settingsPlatformForProvider(settings, activeProvider);
  const canSetBackground = settings && activePlatform
    ? supportsImageBackground(settings.defaultModel, activePlatform)
    : false;
  const referenceImages = referenceImagesByProvider[activeProvider];
  const canGenerateGif = settings && activePlatform ? supportsGifOutput(
    activeProvider,
    settings.defaultModel,
    activePlatform,
  ) : false;
  const canGenerateLayers = settings && activePlatform
    ? supportsLayeredOutput(settings.defaultModel, activePlatform)
    : false;
  const outputFormat: ImageOutputFormat = (canGenerateGif && selectedOutputFormat === "gif") ||
    (canGenerateLayers && (selectedOutputFormat === "layers" || selectedOutputFormat === "svg"))
    ? selectedOutputFormat
    : "png";
  const layeredOutput = outputFormat === "layers" || outputFormat === "svg";
  const imageSize = outputFormat === "svg" && !["1K", "2K"].includes(activeOptions.imageSize)
    ? "2K"
    : activeOptions.imageSize;
  const usesHiggsfieldGifDefaults = canGenerateGif && outputFormat === "gif" &&
    settings?.openaiApiPlatform === "higgsfield";

  const setActiveOption = useCallback(
    <K extends keyof GenerationOptionState>(key: K, value: GenerationOptionState[K]) => {
      setOptionsByProvider((current) => ({
        ...current,
        [activeProvider]: {
          ...current[activeProvider],
          [key]: value,
        },
      }));
    },
    [activeProvider],
  );

  const setBatchCount = useCallback((value: number) => setActiveOption("batchCount", value), [setActiveOption]);
  const setAspectRatio = useCallback((value: string) => setActiveOption("aspectRatio", value), [setActiveOption]);
  const setImageSize = useCallback((value: string) => setActiveOption("imageSize", value), [setActiveOption]);
  const setTemperature = useCallback((value: number) => setActiveOption("temperature", value), [setActiveOption]);
  const setTopP = useCallback((value: number) => setActiveOption("topP", value), [setActiveOption]);
  const setQuality = useCallback((value: string) => setActiveOption("quality", value), [setActiveOption]);
  const setThinkingLevel = useCallback((value: string) => setActiveOption("thinkingLevel", value), [setActiveOption]);
  const setBackground = useCallback((value: ImageBackground) => setActiveOption("background", value), [setActiveOption]);
  const setUnlimited = useCallback((value: boolean) => setActiveOption("unlimited", value), [setActiveOption]);
  const setOutputFormat = useCallback((value: ImageOutputFormat) => {
    setSelectedOutputFormat(value);
    if (value === "layers") {
      setAspectRatio("Auto");
    }
  }, [setAspectRatio]);

  const setReferenceImages: React.Dispatch<React.SetStateAction<ReferenceImageInput[]>> =
    useCallback(
      (update) => {
        setReferenceImagesByProvider((current) => {
          const currentImages = current[activeProvider];
          const nextImages = typeof update === "function" ? update(currentImages) : update;
          return { ...current, [activeProvider]: nextImages };
        });
      },
      [activeProvider],
    );

  const addReferenceImagePaths = useCallback(
    async (paths: string[]) => {
      if (!settings) {
        return 0;
      }
      const provider = settings.defaultProvider;
      const maxReferenceImages = outputFormat === "layers" ? 1 : maxReferenceImagesForSettings(settings);
      const currentImages = referenceImagesByProvider[provider];
      const remaining = maxReferenceImages - currentImages.length;
      const nextPaths = paths.filter((path) =>
        layeredOutput ? /\.(png|jpe?g)$/i.test(path) : isSupportedImagePath(path),
      ).slice(0, Math.max(0, remaining));
      if (nextPaths.length === 0) {
        return 0;
      }
      const nextImages = await Promise.all(nextPaths.map(pathToReferenceImage));
      setReferenceImagesByProvider((current) => ({
        ...current,
        [provider]: [...current[provider], ...nextImages].slice(0, maxReferenceImages),
      }));
      return nextImages.length;
    },
    [layeredOutput, outputFormat, referenceImagesByProvider, settings],
  );

  const applyImportedOptions = useCallback(
    (provider: ImageProviderId, options: Partial<GenerationOptionState>) => {
      setOptionsByProvider((current) => ({
        ...current,
        [provider]: {
          ...current[provider],
          ...options,
        },
      }));
    },
    [],
  );

  const runGeneration = useCallback(async () => {
    if (!settings) {
      return;
    }
    const currentPrompt = await getPrompt();
    const promptSnapshot = getPromptSnapshot();
    const taskId = crypto.randomUUID();
    const request: GenerationRequest = {
      taskId,
      provider: settings.defaultProvider,
      model: settings.defaultModel,
      prompt: currentPrompt,
      promptSnapshot,
      batchCount: layeredOutput ? 1 : activeOptions.batchCount,
      referenceImages,
      outputTemplate: settings.outputTemplate,
      baseUrl: baseUrlForSettings(settings),
      options: {
        ...(usesHiggsfieldGifDefaults ? {} : {
          aspectRatio: activeOptions.aspectRatio,
          imageSize,
        }),
        ...(!layeredOutput ? { temperature: activeOptions.temperature, topP: activeOptions.topP } : {}),
        thinkingLevel: activeOptions.thinkingLevel,
        quality: activeOptions.quality,
        unlimited: shouldRequestUnlimited(settings, activeOptions),
        ...(outputFormat !== "png" ? { outputFormat } : {}),
        ...(!layeredOutput && canSetBackground && background !== "auto" ? { background } : {}),
      },
    };

    await saveCurrentPrompt(promptSnapshot);
    enqueueTask({ id: taskId, mediaType: "image", request, settings });
  }, [
    activeOptions,
    background,
    canSetBackground,
    enqueueTask,
    getPrompt,
    getPromptSnapshot,
    imageSize,
    layeredOutput,
    outputFormat,
    referenceImages,
    settings,
    usesHiggsfieldGifDefaults,
  ]);

  return {
    aspectRatio: activeOptions.aspectRatio,
    batchCount: activeOptions.batchCount,
    imageSize,
    outputFormat,
    canGenerateGif,
    canGenerateLayers,
    layeredOutput,
    canSetBackground,
    background,
    usesHiggsfieldGifDefaults,
    quality: activeOptions.quality,
    temperature: activeOptions.temperature,
    thinkingLevel: activeOptions.thinkingLevel,
    topP: activeOptions.topP,
    unlimited: activeOptions.unlimited,
    runGeneration,
    addReferenceImagePaths,
    applyImportedOptions,
    referenceImages,
    setAspectRatio,
    setBatchCount,
    setBackground,
    setImageSize,
    setOutputFormat,
    setQuality,
    setReferenceImages,
    setTemperature,
    setThinkingLevel,
    setTopP,
    setUnlimited,
  };
}

function maxReferenceImagesForSettings(settings: AppSettings): number {
  return getProviderControlConfig(
    settings.defaultProvider,
    settings.defaultModel,
    settingsPlatformForProvider(settings, settings.defaultProvider),
  ).maxReferenceImages;
}

function baseUrlForSettings(settings: AppSettings) {
  if (settings.defaultProvider === "experimental") {
    // Rust reads the OpenRouter endpoint from settings for this route.
    return null;
  }
  if (settings.defaultProvider === "gpt-image") {
    if (settings.openaiApiPlatform === "higgsfield") {
      return null;
    }
    return settings.openaiApiPlatform === "openrouter"
      ? settings.openrouterBaseUrl
      : settings.openaiBaseUrl;
  }
  if (settings.defaultProvider === "grok-imagine") {
    return settings.grokApiPlatform === "higgsfield" ? null : settings.xaiBaseUrl;
  }
  return settings.nanoBananaApiPlatform === "higgsfield" ? null : settings.optionalBaseUrl;
}

function shouldRequestUnlimited(settings: AppSettings, options: GenerationOptionState) {
  return (
    settings.defaultProvider === "nano-banana" &&
    settings.nanoBananaApiPlatform === "higgsfield" &&
    settings.defaultModel === "nano_banana_2" &&
    options.imageSize.toLowerCase() !== "4k" &&
    options.unlimited
  );
}
