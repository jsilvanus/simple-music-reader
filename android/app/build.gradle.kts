import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.chaquo.python")
}

val localProps = Properties().apply {
    val file = rootProject.file("local.properties")
    if (file.exists()) {
        file.inputStream().use { load(it) }
    }
}

val configuredBuildPython: String? =
    providers.gradleProperty("chaquopy.buildPython").orNull
        ?: localProps.getProperty("chaquopy.buildPython")

val configuredBuildDir: String? =
    providers.gradleProperty("smr.buildDir").orNull
        ?: localProps.getProperty("smr.buildDir")
if (!configuredBuildDir.isNullOrBlank()) {
    layout.buildDirectory.set(file(configuredBuildDir))
}

val configuredAbis: List<String> = (
    providers.gradleProperty("smr.abis").orNull
        ?: localProps.getProperty("smr.abis")
)?.split(",")
    ?.map { it.trim() }
    ?.filter { it.isNotEmpty() }
    ?.takeIf { it.isNotEmpty() }
    ?: listOf("arm64-v8a", "x86_64")

android {
    namespace = "fi.simplemusicreader.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "fi.simplemusicreader.app"
        minSdk = 24
        targetSdk = 35
        versionCode = 8
        versionName = "0.1.7-alpha"

        ndk {
            abiFilters += configuredAbis
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

chaquopy {
    defaultConfig {
        version = "3.10"
        if (configuredBuildPython != null) {
            buildPython(configuredBuildPython)
        } else if (System.getProperty("os.name").lowercase().contains("win")) {
            buildPython("py", "-3.10")
        } else {
            buildPython("python3.10")
        }
        pip {
            install("numpy")
            install("opencv-python-headless")
            install("pillow")
        }
    }
    sourceSets {
        getByName("main") {
            srcDir("../../src")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.exifinterface:exifinterface:1.3.7")

    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("androidx.webkit:webkit:1.12.1")

    implementation("com.google.mlkit:text-recognition:16.0.1")
    implementation("com.google.android.gms:play-services-mlkit-document-scanner:16.0.0")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    debugImplementation("androidx.compose.ui:ui-tooling")
}
