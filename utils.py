import shutil
import rawpy
from PIL import Image, ImageFile
from pathlib import Path

ImageFile.LOAD_TRUNCATED_IMAGES = True

def extract_image(file_path):
    """
    Extract an image or thumbnail from mixed media files, including RAW formats.
    """
    path = Path(file_path)
    # Common raw extensions supported by rawpy
    raw_extensions = {'.arw', '.cr2', '.nef', '.dng'}
    
    try:
        if path.suffix.lower() in raw_extensions:
            # Open the raw file and extract the built-in thumbnail using rawpy
            with rawpy.imread(str(path)) as raw:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        import io
                        return Image.open(io.BytesIO(thumb.data)).convert('RGB')
                    elif thumb.format == rawpy.ThumbFormat.BITMAP:
                        return Image.fromarray(thumb.data).convert('RGB')
                except rawpy.LibRawNoThumbnailError:
                    # Fallback to a quick postprocess (half_size) if no thumbnail exists 
                    # This avoids full processing time but is guaranteed to produce an image
                    rgb = raw.postprocess(half_size=True, use_camera_wb=True)
                    return Image.fromarray(rgb).convert('RGB')
        else:
            # Handle regular image formats (jpg, png, etc.)
            return Image.open(str(path)).convert('RGB')
    except Exception as e:
        print(f"Error extracting {path.name}: {e}")
        return None

def organize_file(src_path, dest_dir, category, is_best=False):
    """
    Move (or copy) the file to its categorized destination directory.
    If 'is_best' is True, it goes into the /Best subfolder within the category.
    """
    src = Path(src_path)
    dest_base = Path(dest_dir)
    
    # Base category folder
    cat_dir = dest_base / category
    
    # Uncertain or Best Subfolder logic
    if is_best and category != "_UNCERTAIN":
        cat_dir = cat_dir / "Best"
        
    # Ensure the directory exists
    cat_dir.mkdir(parents=True, exist_ok=True)
    
    dest = cat_dir / src.name
    
    # Handle filename collision by appending a counter
    counter = 1
    while dest.exists():
        dest = cat_dir / f"{src.stem}_{counter}{src.suffix}"
        counter += 1
        
    try:
        # We copy for safety so the source is not destroyed during testing/usage
        shutil.copy2(src, dest)
        return str(dest)
    except Exception as e:
        print(f"Error organizing {src.name} to {dest}: {e}")
        return None
