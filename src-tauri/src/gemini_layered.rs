use crate::{
    gemini,
    gemini_models::NANO_BANANA_3,
    models::{AppSettings, GenerationRequest, ImageBackground, ImageOutputFormat},
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use quick_xml::{events::Event, Reader};
use reqwest::{Client, Proxy, Url};
use serde_json::{json, Value};
use std::{io::Cursor, time::Duration};

const MAX_INPUT_BYTES: usize = 20 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 384 * 1024 * 1024;
const MAX_OUTPUT_FILE_BYTES: usize = 100 * 1024 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct Artwork {
    pub(crate) images: Vec<Vec<u8>>,
    pub(crate) svg: Option<Vec<u8>>,
}

pub(crate) fn validate_request(request: &GenerationRequest) -> Result<(), String> {
    if request.model != NANO_BANANA_3 {
        return Err("Layered output requires Nano Banana 3 on Gemini.".to_string());
    }
    if request.batch_count != 1 {
        return Err("Layered output generates one export per request.".to_string());
    }
    if request
        .options
        .background
        .is_some_and(|mode| mode != ImageBackground::Auto)
    {
        return Err("Layered output uses the model's automatic background.".to_string());
    }
    let references = request.reference_images.as_deref().unwrap_or_default();
    if references
        .iter()
        .map(|image| image.data.len())
        .sum::<usize>()
        > MAX_INPUT_BYTES
    {
        return Err("Layered source images exceed the 20 MiB inline request limit.".to_string());
    }
    if request.options.output_format() == ImageOutputFormat::Layers && references.len() != 1 {
        return Err("PNG Layers requires exactly one source image.".to_string());
    }
    if request.options.output_format() == ImageOutputFormat::Svg
        && request
            .options
            .image_size
            .as_deref()
            .is_some_and(|size| !matches!(size, "1K" | "2K"))
    {
        return Err("Layered SVG size must be 1K or 2K.".to_string());
    }
    Ok(())
}

pub(crate) async fn generate(
    request: &GenerationRequest,
    settings: &AppSettings,
) -> Result<Artwork, String> {
    let body = build_body(request)?;
    let base = crate::google_veo::normalize_api_base_url(settings.optional_base_url.clone());
    let url = Url::parse(&format!("{base}/interactions"))
        .map_err(|_| "Invalid Gemini API base URL.".to_string())?;
    let loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if (url.scheme() != "https" && !(url.scheme() == "http" && loopback))
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(
            "Gemini layered output requires an HTTPS API base URL or local HTTP endpoint."
                .to_string(),
        );
    }
    let api_key = crate::local_config::get_gemini_api_key().map_err(|error| error.to_string())?;
    let mut builder = Client::builder()
        .timeout(Duration::from_secs(crate::image_request_timeout(
            request, settings,
        )))
        .redirect(reqwest::redirect::Policy::none());
    if let Some(proxy) = crate::provider_proxy("nano-banana", settings) {
        builder = builder.proxy(Proxy::all(proxy).map_err(|_| "Invalid Gemini proxy URL.")?);
    }
    let mut response = builder
        .build()
        .map_err(|_| "Could not build the Gemini client.")?
        .post(url)
        .header("x-goog-api-key", api_key)
        .header("Api-Revision", "2026-05-20")
        .json(&body)
        .send()
        .await
        .map_err(|_| "Gemini layered request failed.")?;
    if !response.status().is_success() {
        return Err(format!(
            "Gemini layered request failed (HTTP {}).",
            response.status()
        ));
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "Could not read Gemini layered output.")?
    {
        if bytes.len() + chunk.len() > MAX_RESPONSE_BYTES {
            return Err("Gemini layered response exceeds the 384 MiB download limit.".to_string());
        }
        bytes.extend_from_slice(&chunk);
    }
    let body: Value =
        serde_json::from_slice(&bytes).map_err(|_| "Invalid Gemini layered response.")?;
    drop(bytes);
    parse_artwork(&body, request.options.output_format())
}

fn build_body(request: &GenerationRequest) -> Result<Value, String> {
    let format = request.options.output_format();
    let mut input = Vec::new();
    for image in request.reference_images.as_deref().unwrap_or_default() {
        let expected = match image.mime_type.as_str() {
            "image/png" => image::ImageFormat::Png,
            "image/jpeg" => image::ImageFormat::Jpeg,
            _ => return Err("Layered output accepts PNG and JPEG source images.".to_string()),
        };
        let bytes = STANDARD
            .decode(&image.data)
            .map_err(|_| "Layered source image has invalid base64.")?;
        if image::guess_format(&bytes).ok() != Some(expected)
            || image::ImageReader::with_format(Cursor::new(&bytes), expected)
                .into_dimensions()
                .is_err()
        {
            return Err("Layered source image does not match its declared format.".to_string());
        }
        input.push(json!({"type": "image", "mime_type": image.mime_type, "data": image.data}));
    }

    let mut prompt = request.prompt.trim().to_string();
    let mut config = serde_json::Map::new();
    let default_thinking = if format == ImageOutputFormat::Layers {
        "high"
    } else {
        "medium"
    };
    config.insert(
        "thinking_level".into(),
        json!(gemini::supported_thinking_level(request).unwrap_or(default_thinking)),
    );
    if format == ImageOutputFormat::Layers {
        prompt.push_str("\n\nDecompose the source into 3 to 6 separate, full-canvas PNG layers at their original positions and scale. Return the opaque inpainted background first, then the transparent foreground layers in stacking order. Do not crop or recenter layers.");
    } else {
        config.insert("image_config".into(), json!({"task": "svg_layering"}));
        if prompt.is_empty() {
            prompt = "Create an editable layered SVG from the reference image.".to_string();
        }
    }
    input.push(json!({"type": "text", "text": prompt.trim()}));
    let mut response_format = json!({
        "type": "image",
        "image_size": gemini::supported_image_size(request).unwrap_or("2K"),
    });
    if let Some(ratio) = gemini::supported_aspect_ratio(request) {
        response_format["aspect_ratio"] = json!(ratio);
    }
    if format == ImageOutputFormat::Layers {
        response_format["mime_type"] = json!("image/png");
    }
    let mut body = json!({
        "model": NANO_BANANA_3, "store": false, "input": input,
        "generation_config": config, "response_format": response_format,
    });
    if format == ImageOutputFormat::Svg {
        body["response_modalities"] = json!(["text", "image"]);
    }
    Ok(body)
}

fn parse_artwork(body: &Value, format: ImageOutputFormat) -> Result<Artwork, String> {
    if body["status"].as_str() != Some("completed") {
        return Err("Gemini did not complete the layered output.".to_string());
    }
    let mut artwork = Artwork {
        images: Vec::new(),
        svg: None,
    };
    let mut canvas = None;
    for step in body["steps"].as_array().into_iter().flatten() {
        if step["type"] != "model_output" {
            continue;
        }
        for part in step["content"].as_array().into_iter().flatten() {
            if part["type"] != "image" {
                continue;
            }
            let data = part["data"]
                .as_str()
                .ok_or("Gemini returned missing image data.")?;
            if data.len() > MAX_OUTPUT_FILE_BYTES * 4 / 3 + 4 {
                return Err("Gemini returned an image over the 100 MiB file limit.".to_string());
            }
            let bytes = STANDARD
                .decode(data)
                .map_err(|_| "Gemini returned invalid image data.")?;
            if bytes.len() > MAX_OUTPUT_FILE_BYTES {
                return Err("Gemini returned an image over the 100 MiB file limit.".to_string());
            }
            match part["mime_type"].as_str() {
                Some("image/png") if artwork.images.len() < 6 => {
                    let dimensions = png_dimensions(&bytes)?;
                    if canvas.is_some_and(|previous| previous != dimensions) {
                        return Err(
                            "Gemini returned layers with different canvas sizes.".to_string()
                        );
                    }
                    canvas = Some(dimensions);
                    artwork.images.push(bytes);
                }
                Some("image/svg+xml")
                    if format == ImageOutputFormat::Svg && artwork.svg.is_none() =>
                {
                    validate_svg(&bytes)?;
                    artwork.svg = Some(bytes);
                }
                _ => return Err("Gemini returned an unexpected layered output file.".to_string()),
            }
        }
    }
    match format {
        ImageOutputFormat::Layers if (3..=6).contains(&artwork.images.len()) => Ok(artwork),
        ImageOutputFormat::Svg if artwork.images.len() == 1 && artwork.svg.is_some() => Ok(artwork),
        _ => Err("Gemini returned an incomplete layered export.".to_string()),
    }
}

fn png_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    let invalid = |_| "Gemini returned a corrupt or oversized PNG.".to_string();
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(23_000);
    limits.max_image_height = Some(23_000);
    limits.max_alloc = Some(320 * 1024 * 1024);
    reader.limits(limits);
    let image = reader.decode().map_err(invalid)?;
    Ok((image.width(), image.height()))
}

fn validate_svg(bytes: &[u8]) -> Result<(), String> {
    let invalid = || "Gemini returned an invalid SVG document.".to_string();
    let text = std::str::from_utf8(bytes).map_err(|_| invalid())?;
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut depth = 0;
    let mut root_seen = false;
    loop {
        match reader.read_event().map_err(|_| invalid())? {
            event @ (Event::Start(_) | Event::Empty(_)) => {
                let element = match &event {
                    Event::Start(element) | Event::Empty(element) => element,
                    _ => unreachable!(),
                };
                if depth == 0 {
                    if root_seen || element.local_name().as_ref() != b"svg" {
                        return Err(invalid());
                    }
                    root_seen = true;
                }
                if matches!(event, Event::Start(_)) {
                    depth += 1;
                }
            }
            Event::End(_) if depth > 0 => depth -= 1,
            Event::Eof if root_seen && depth == 0 => return Ok(()),
            Event::Eof | Event::End(_) | Event::DocType(_) | Event::PI(_) => return Err(invalid()),
            Event::Text(text) if depth == 0 && !text.is_empty() => return Err(invalid()),
            Event::CData(_) | Event::GeneralRef(_) if depth == 0 => return Err(invalid()),
            _ => {}
        }
    }
}
