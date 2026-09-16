//! Probe: does this device actually support VK_KHR_cooperative_matrix, and with which
//! (M,N,K,AType,BType,CType,ResultType,scope) combinations? Struct layouts cited verbatim from
//! ~/Workspace/Vulkan-Headers/include/vulkan/vulkan_core.h:13495-13579. Not a kernel — a real
//! capability read, the concrete thing needed before writing anything against this extension.
use modelfold::gpu::*;
use std::ffi::{c_char, c_void};

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}
const RTLD_NOW: i32 = 2;

const ST_PHYS_DEV_FEATURES2: i32 = 1000059000;
const ST_PHYS_DEV_COOPMAT_FEATURES_KHR: i32 = 1000506000;
const ST_COOPMAT_PROPERTIES_KHR: i32 = 1000506001;

#[repr(C)]
struct PhysDevCoopmatFeaturesKHR {
    s_type: i32,
    p_next: *mut c_void,
    cooperative_matrix: u32,
    cooperative_matrix_robust_buffer_access: u32,
}

#[repr(C)]
struct PhysDevFeatures2 {
    s_type: i32,
    p_next: *mut c_void,
    features: [u8; 220], // VkPhysicalDeviceFeatures (55 x VkBool32) — unused fields, just padding
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CoopMatPropsKHR {
    s_type: i32,
    p_next: *mut c_void,
    m_size: u32,
    n_size: u32,
    k_size: u32,
    a_type: i32,
    b_type: i32,
    c_type: i32,
    result_type: i32,
    saturating_accum: u32,
    scope: i32,
}

fn component_name(t: i32) -> &'static str {
    match t {
        0 => "f16",
        1 => "f32",
        2 => "f64",
        3 => "s8",
        4 => "s16",
        5 => "s32",
        6 => "s64",
        7 => "u8",
        8 => "u16",
        9 => "u32",
        10 => "u64",
        1000141000 => "bf16",
        _ => "other",
    }
}
fn scope_name(s: i32) -> &'static str {
    match s {
        1 => "device",
        2 => "workgroup",
        3 => "subgroup",
        5 => "queue_family",
        _ => "other",
    }
}

type GetPhysDevFeatures2 = unsafe extern "C" fn(PhysicalDevice, *mut PhysDevFeatures2);
type GetCoopMatProps = unsafe extern "C" fn(PhysicalDevice, *mut u32, *mut CoopMatPropsKHR) -> i32;

fn main() {
    let vk = match unsafe { Vk::load() } {
        Ok(v) => v,
        Err(e) => {
            println!("SKIP: {e}");
            return;
        }
    };
    println!("device: {}", vk.device_name);
    unsafe {
        let lib = dlopen(b"libvulkan.so.1\0".as_ptr().cast::<c_char>(), RTLD_NOW);
        let gipa_ptr = dlsym(lib, b"vkGetInstanceProcAddr\0".as_ptr().cast::<c_char>());
        let gipa: GetProcAddr = std::mem::transmute(gipa_ptr);
        let get_features2: GetPhysDevFeatures2 = std::mem::transmute(gipa(
            vk.instance,
            b"vkGetPhysicalDeviceFeatures2\0".as_ptr().cast::<c_char>(),
        ));
        let get_coopmat_props: GetCoopMatProps = std::mem::transmute(gipa(
            vk.instance,
            b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0"
                .as_ptr()
                .cast::<c_char>(),
        ));

        let mut coopmat_feat = PhysDevCoopmatFeaturesKHR {
            s_type: ST_PHYS_DEV_COOPMAT_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            cooperative_matrix: 0,
            cooperative_matrix_robust_buffer_access: 0,
        };
        let mut feat2 = PhysDevFeatures2 {
            s_type: ST_PHYS_DEV_FEATURES2,
            p_next: (&mut coopmat_feat as *mut PhysDevCoopmatFeaturesKHR).cast(),
            features: [0u8; 220],
        };
        get_features2(vk.pd, &mut feat2);
        println!(
            "cooperativeMatrix feature: {}  (robustBufferAccess: {})",
            coopmat_feat.cooperative_matrix != 0,
            coopmat_feat.cooperative_matrix_robust_buffer_access != 0
        );

        if coopmat_feat.cooperative_matrix == 0 {
            println!("cooperative matrix NOT supported on this device — stopping here.");
            return;
        }

        let mut count = 0u32;
        check(
            get_coopmat_props(vk.pd, &mut count, std::ptr::null_mut()),
            "coopmat props count",
        );
        println!("supported (M,N,K,A,B,C,Result,sat,scope) combinations: {count}");
        let mut props = vec![
            CoopMatPropsKHR {
                s_type: ST_COOPMAT_PROPERTIES_KHR,
                p_next: std::ptr::null_mut(),
                m_size: 0,
                n_size: 0,
                k_size: 0,
                a_type: 0,
                b_type: 0,
                c_type: 0,
                result_type: 0,
                saturating_accum: 0,
                scope: 0,
            };
            count as usize
        ];
        check(
            get_coopmat_props(vk.pd, &mut count, props.as_mut_ptr()),
            "coopmat props read",
        );
        for p in &props {
            println!(
                "  M{} N{} K{} | A={} B={} C={} Result={} | sat={} scope={}",
                p.m_size,
                p.n_size,
                p.k_size,
                component_name(p.a_type),
                component_name(p.b_type),
                component_name(p.c_type),
                component_name(p.result_type),
                p.saturating_accum != 0,
                scope_name(p.scope)
            );
        }
    }
}
