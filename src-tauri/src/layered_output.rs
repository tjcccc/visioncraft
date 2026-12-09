use crate::{
    filename_template::resolve_output_path,
    gemini_layered::Artwork,
    image_meta,
    models::{AppSettings, GenerationBatch, GenerationRequest, OutputImage},
};
use chrono::{DateTime, Local, Utc};
use serde_json::json;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use uuid::Uuid;

pub(crate) fn check_destination(path: &Path) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err("Choose a new folder for the layered export.".to_string()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!(
            "Could not inspect the layered export folder: {error}"
        )),
    }
}

pub(crate) struct SavedArtwork {
    pub(crate) directory: PathBuf,
    pub(crate) png_paths: Vec<PathBuf>,
    pub(crate) svg_path: Option<PathBuf>,
}

pub(crate) fn save(path: &Path, artwork: Artwork) -> Result<SavedArtwork, String> {
    check_destination(path)?;
    let absolute = std::path::absolute(path).map_err(|error| error.to_string())?;
    let parent = absolute
        .parent()
        .ok_or("Layered export needs a parent folder.")?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("Could not create the export parent folder: {error}"))?;
    let name = absolute
        .file_name()
        .ok_or("Invalid layered export folder name.")?;
    let directory = parent
        .canonicalize()
        .map_err(|error| error.to_string())?
        .join(name);
    fs::create_dir(&directory)
        .map_err(|error| format!("Could not create the layered export folder: {error}"))?;

    let mut files = Vec::new();
    let result = (|| {
        let mut write = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            files.push(path.clone());
            file.write_all(bytes)?;
            Ok::<PathBuf, std::io::Error>(path)
        };
        let mut png_paths = Vec::new();
        for (index, bytes) in artwork.images.iter().enumerate() {
            let name = match (artwork.svg.is_some(), index) {
                (true, _) => "preview.png".to_string(),
                (false, 0) => "layer_00_background.png".to_string(),
                (false, index) => format!("layer_{index:02}.png"),
            };
            png_paths.push(write(&name, bytes)?);
        }
        let svg_path = artwork
            .svg
            .as_deref()
            .map(|bytes| write("artwork.svg", bytes))
            .transpose()?;
        Ok::<SavedArtwork, std::io::Error>(SavedArtwork {
            directory: directory.clone(),
            png_paths,
            svg_path,
        })
    })();
    result.map_err(|error| {
        for path in files {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_dir(directory);
        format!("Could not save the layered export: {error}")
    })
}

pub(crate) fn save_desktop(
    mut artwork: Artwork,
    request: &GenerationRequest,
    settings: &AppSettings,
    batch: &GenerationBatch,
    timestamp: DateTime<Local>,
) -> Result<Vec<OutputImage>, String> {
    let format = request.options.output_format();
    let path = resolve_output_path(
        &settings.output_directory,
        &request.output_template,
        "gemini",
        crate::filename_model(&request.model),
        "001",
        &crate::short_id(&batch.id),
        format.extension(),
        timestamp,
    )
    .map_err(|error| error.to_string())?;
    let created_at = Utc::now();
    let image_ids: Vec<_> = artwork
        .images
        .iter()
        .map(|_| Uuid::new_v4().to_string())
        .collect();
    for (bytes, id) in artwork.images.iter_mut().zip(&image_ids) {
        let metadata = json!({
            "schemaVersion": 1, "promptSnapshot": batch.prompt_snapshot, "renderedPrompt": request.prompt,
            "provider": request.provider, "model": request.model, "platform": "gemini",
            "options": request.options, "batchId": batch.id, "imageId": id,
            "createdAt": created_at, "batchCreatedAt": batch.created_at,
        });
        let png = image_meta::embed_png_itxt(bytes, "prompt", request.prompt.trim());
        *bytes = image_meta::embed_png_itxt(&png, "sozocraft", &metadata.to_string());
    }
    let saved = save(&path, artwork)?;
    let metadata = json!({
        "exportDirectory": saved.directory, "svgPath": saved.svg_path,
        "outputFormat": format,
    });
    Ok(saved
        .png_paths
        .into_iter()
        .zip(image_ids)
        .map(|(path, id)| OutputImage {
            id,
            batch_id: batch.id.clone(),
            provider: request.provider.clone(),
            model: request.model.clone(),
            filename: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            path: path.to_string_lossy().into_owned(),
            created_at,
            prompt_snapshot: batch.prompt_snapshot.clone(),
            metadata: Some(metadata.clone()),
        })
        .collect())
}
