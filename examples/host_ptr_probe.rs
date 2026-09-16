//! **Will this driver import a FILE-BACKED host pointer as device memory?**
//!
//! `VK_EXT_external_memory_host` is what would make the GPU's KV disk-backed: `mmap(MAP_SHARED)` a
//! file, import the pointer, and the buffer becomes page-cache resident — the kernel evicts cold
//! blocks to SSD and the device still reads them. `vkAllocateMemory(HOST_VISIBLE)` cannot do this;
//! its pages are anonymous and driver-owned, so a KV bigger than free RAM OOM-kills instead of
//! spilling.
//!
//! The import failed with `VK_ERROR_OUT_OF_DEVICE_MEMORY` on a 2 MB buffer, which is not a size
//! problem, so this separates the two candidate causes by running BOTH mappings through the
//! identical import path:
//!
//! * **ANON** — `mmap(MAP_ANONYMOUS|MAP_PRIVATE)`, memory the driver can pin.
//! * **FILE** — `mmap(MAP_SHARED)` of a real file, memory the kernel may evict.
//!
//! If ANON succeeds and FILE fails, the extension works and the driver is refusing *evictable*
//! memory — which is the whole property wanted, and means the disk tier needs explicit staging
//! (what `tier.rs` does with `pread`) rather than a mapping. If both fail, the import path is wrong.
//!
//!     cargo run -p modelfold --release --example host_ptr_probe -- [dir]
use modelfold::gpu::vulkan::Vk;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/mnt/storage/kvtier".into());
    let vk = match unsafe { Vk::load() } {
        Ok(v) => v,
        Err(e) => {
            eprintln!("no Vulkan device: {e}");
            std::process::exit(2);
        }
    };
    println!(
        "VK_EXT_external_memory_host present+enabled: {}",
        vk.has_exthost
    );
    if !vk.has_exthost {
        std::process::exit(1);
    }
    let bytes = 2 * 1024 * 1024u64;
    let path = std::path::PathBuf::from(&dir).join("host_ptr_probe.bin");
    let _ = std::fs::create_dir_all(&dir);

    // ANON FIRST. Order is not cosmetic here: a failed import appears to register the pointer with
    // the driver, so running the file attempt first made a subsequent anon import fail that had
    // succeeded on its own. Measured both ways before this was written down.
    let anon_ok = unsafe { vk.import_anon_probe(bytes) };
    println!(
        "  ANON import   (mmap MAP_ANONYMOUS):           {}",
        if anon_ok { "OK" } else { "REFUSED" }
    );

    let file_ok = unsafe {
        vk.buffer_from_host_ptr(&path, bytes, modelfold::gpu::vulkan::BUFFER_USAGE_STORAGE)
            .is_some()
    };
    println!(
        "  FILE-backed import (mmap MAP_SHARED of {}): {}",
        path.display(),
        if file_ok { "OK" } else { "REFUSED" }
    );

    println!();
    match (anon_ok, file_ok) {
        (true, true) => println!("BOTH — the disk tier can be a MAPPING."),
        (true, false) => println!(
            "ANON only — the import path is CORRECT and this driver refuses evictable file-backed \
mappings. The GPU DMAs imported pages with no fault handling, so they must be PINNED, and a \
page-cache mapping is by definition evictable. A device disk tier must therefore STAGE explicitly \
(pread into a pinned window), as tier.rs does and as pool_fill already structurally does — it \
cannot be an mmap."
        ),
        (false, _) => println!("NEITHER — the import path itself is wrong, not the backing."),
    }
    std::process::exit(i32::from(!(anon_ok || file_ok)));
}
