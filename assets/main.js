// Y2K Digital Cyberpunk Particle System

const canvas = document.getElementById('fx');
const ctx = canvas.getContext('2d');

let particles = [];
let bursts = [];
let trails = [];
let width, height;
let dpr = window.devicePixelRatio || 1;

// Mouse/Touch state
const pointer = {
  x: 0,
  y: 0,
  isDown: false,
  prevX: 0,
  prevY: 0
};

// Configuration
const CONFIG = {
  particleCount: 2500,
  baseSpeed: 0.5,
  interactionRadius: 150,
  interactionStrength: 3,
  trailLength: 8,
  colors: [
    '#00ffff', // Cyan
    '#ff00ff', // Magenta
    '#ffff00', // Yellow
    '#00ff7f', // Spring Green
    '#ff4500'  // Orange Red
  ],
  reducedMotionCount: 500
};

// Performance tracking
let lastTime = performance.now();
let frameTime = 0;
let fps = 60;
const checkInterval = 1000;
let lastCheck = 0;

// Utility functions
const random = (min, max) => Math.random() * (max - min) + min;

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

// Resize handler with throttling
let resizeTimeout;
function handleResize() {
  clearTimeout(resizeTimeout);
  resizeTimeout = setTimeout(() => {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    initParticles();
  }, 150);
}

// Particle class
class Particle {
  constructor() {
    this.reset();
  }

  reset() {
    this.x = random(0, width);
    this.y = random(0, height);
    this.vx = random(-CONFIG.baseSpeed, CONFIG.baseSpeed);
    this.vy = random(-CONFIG.baseSpeed, CONFIG.baseSpeed);
    this.life = random(0.5, 1);
    this.maxLife = random(0.5, 1);
    this.size = random(0.5, 2.5);
    this.color = CONFIG.colors[Math.floor(random(0, CONFIG.colors.length))];
    this.hueShift = random(-20, 20);
    this.alpha = random(0.3, 0.8);
  }

  update(dt) {
    // Flow field motion using sin/cos for cyber feel
    const noiseX = Math.sin(this.y * 0.005 + frameTime * 0.001) * 0.5;
    const noiseY = Math.cos(this.x * 0.005 + frameTime * 0.001) * 0.5;

    this.vx += noiseX * 0.1;
    this.vy += noiseY * 0.1;

    // Dampen velocity
    this.vx *= 0.99;
    this.vy *= 0.99;

    // Apply velocity
    this.x += this.vx;
    this.y += this.vy;

    // Life cycle
    this.life -= dt * 0.2;

    // Interaction with pointer
    const dx = pointer.x - this.x;
    const dy = pointer.y - this.y;
    const dist = Math.sqrt(dx * dx + dy * dy);

    if (dist < CONFIG.interactionRadius) {
      const force = (CONFIG.interactionRadius - dist) / CONFIG.interactionRadius;
      const angle = Math.atan2(dy, dx);

      if (pointer.isDown) {
        // Pull towards pointer when down/long press
        this.vx += Math.cos(angle) * force * CONFIG.interactionStrength * 2;
        this.vy += Math.sin(angle) * force * CONFIG.interactionStrength * 2;
      } else {
        // Slight attraction normally
        this.vx += Math.cos(angle) * force * CONFIG.interactionStrength * 0.3;
        this.vy += Math.sin(angle) * force * CONFIG.interactionStrength * 0.3;
      }
    }

    // Screen wrapping
    if (this.x < -50) this.x = width + 50;
    if (this.x > width + 50) this.x = -50;
    if (this.y < -50) this.y = height + 50;
    if (this.y > height + 50) this.y = -50;

    // Reset if dead
    if (this.life <= 0) {
      this.reset();
    }
  }

  draw() {
    const opacity = this.alpha * this.life;

    ctx.beginPath();
    ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
    ctx.fillStyle = this.color;
    ctx.globalAlpha = opacity;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

// Burst particle for click/tap effects
class BurstParticle {
  constructor(x, y, color) {
    this.x = x;
    this.y = y;
    const angle = random(0, Math.PI * 2);
    const speed = random(2, 8);
    this.vx = Math.cos(angle) * speed;
    this.vy = Math.sin(angle) * speed;
    this.life = 1;
    this.size = random(1, 4);
    this.color = color || CONFIG.colors[Math.floor(random(0, CONFIG.colors.length))];
  }

  update(dt) {
    this.x += this.vx;
    this.y += this.vy;
    this.vx *= 0.95;
    this.vy *= 0.95;
    this.life -= dt * 2;
    this.size *= 0.97;
  }

  draw() {
    ctx.beginPath();
    ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
    ctx.fillStyle = this.color;
    ctx.globalAlpha = this.life;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

// Initialize particles
function initParticles() {
  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const count = prefersReducedMotion ? CONFIG.reducedMotionCount : CONFIG.particleCount;

  particles = [];
  for (let i = 0; i < count; i++) {
    particles.push(new Particle());
  }
}

// Create burst effect
function createBurst(x, y) {
  for (let i = 0; i < 30; i++) {
    bursts.push(new BurstParticle(x, y));
  }
}

// Update trail
function updateTrail() {
  if (pointer.x !== 0 && pointer.y !== 0) {
    trails.push({ x: pointer.x, y: pointer.y, life: 1 });

    if (trails.length > CONFIG.trailLength) {
      trails.shift();
    }
  }

  trails.forEach(t => t.life -= 0.1);
  trails = trails.filter(t => t.life > 0);
}

// Draw trail as neon spline
function drawTrail() {
  if (trails.length < 2) return;

  ctx.beginPath();
  ctx.moveTo(trails[0].x, trails[0].y);

  for (let i = 1; i < trails.length - 1; i++) {
    const xc = (trails[i].x + trails[i + 1].x) / 2;
    const yc = (trails[i].y + trails[i + 1].y) / 2;
    ctx.quadraticCurveTo(trails[i].x, trails[i].y, xc, yc);
  }

  ctx.strokeStyle = '#00ffff';
  ctx.lineWidth = 2;
  ctx.globalAlpha = 0.6;
  ctx.shadowColor = '#00ffff';
  ctx.shadowBlur = 20;
  ctx.stroke();
  ctx.shadowBlur = 0;
  ctx.globalAlpha = 1;
}

// Animation loop
function animate(currentTime) {
  const dt = (currentTime - lastTime) / 1000;
  lastTime = currentTime;
  frameTime += dt * 1000;

  // FPS-based performance adjustment
  if (currentTime - lastCheck > checkInterval) {
    fps = Math.round(1000 / (dt * 1000));
    lastCheck = currentTime;

    // Adjust particle count based on FPS
    if (fps < 30 && particles.length > CONFIG.reducedMotionCount) {
      particles = particles.slice(0, CONFIG.reducedMotionCount);
    }
  }

  // Clear with fade effect
  ctx.fillStyle = 'rgba(10, 0, 21, 0.1)';
  ctx.fillRect(0, 0, width, height);

  // Use additive blending for glow effect
  ctx.globalCompositeOperation = 'lighter';

  // Update and draw particles
  particles.forEach(p => {
    p.update(dt);
    p.draw();
  });

  // Update and draw bursts
  bursts.forEach((b, index) => {
    b.update(dt);
    b.draw();
    if (b.life <= 0) {
      bursts.splice(index, 1);
    }
  });

  // Update and draw trail
  updateTrail();
  drawTrail();

  // Reset composite operation
  ctx.globalCompositeOperation = 'source-over';

  requestAnimationFrame(animate);
}

// Event listeners
function setupEventListeners() {
  // Mouse events
  window.addEventListener('mousemove', (e) => {
    pointer.x = e.clientX;
    pointer.y = e.clientY;
  });

  window.addEventListener('mousedown', (e) => {
    pointer.isDown = true;
    createBurst(e.clientX, e.clientY);
  });

  window.addEventListener('mouseup', () => {
    pointer.isDown = false;
  });

  // Touch events
  window.addEventListener('touchstart', (e) => {
    e.preventDefault();
    const touch = e.touches[0];
    pointer.x = touch.clientX;
    pointer.y = touch.clientY;
    pointer.isDown = true;
  }, { passive: false });

  window.addEventListener('touchmove', (e) => {
    e.preventDefault();
    const touch = e.touches[0];
    pointer.x = touch.clientX;
    pointer.y = touch.clientY;
  }, { passive: false });

  window.addEventListener('touchend', () => {
    pointer.isDown = false;
  });

  // Resize
  window.addEventListener('resize', handleResize);

  // Parallax effect on hero
  const hero = document.querySelector('.hero-content');
  window.addEventListener('mousemove', (e) => {
    const moveX = (e.clientX - width / 2) / 50;
    const moveY = (e.clientY - height / 2) / 50;
    hero.style.transform = `translateX(${moveX}px) translateY(${moveY}px)`;
  });
}

// Initialize
function init() {
  width = window.innerWidth;
  height = window.innerHeight;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.scale(dpr, dpr);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  initParticles();
  setupEventListeners();

  // Set initial pointer position to center
  pointer.x = width / 2;
  pointer.y = height / 2;

  requestAnimationFrame(animate);

  // Load initial images
  appendImages(12);
}

// Gallery functionality
const grid = document.getElementById('image-grid');
const loadMoreBtn = document.getElementById('load-more');

// Generate random unique image URL
function getRandomImageUrl(width, height) {
  const randomId = Math.floor(Math.random() * 1000);
  return `https://picsum.photos/${width}/${height}?random=${randomId}`;
}

// Create and append image cards
function appendImages(count) {
  for (let i = 0; i < count; i++) {
    const card = document.createElement('div');
    card.className = 'image-card';

    const img = document.createElement('img');
    img.alt = 'Random image';
    img.loading = 'lazy';

    // Set image URL with random dimensions for variety
    const size = 400 + Math.floor(Math.random() * 200);
    img.src = getRandomImageUrl(size, size);

    // Handle image load
    img.onload = () => {
      img.classList.add('loaded');
    };

    // Handle image error - replace with another
    img.onerror = () => {
      img.src = getRandomImageUrl(size, size);
    };

    // Make image clickable to open in new tab
    const link = document.createElement('a');
    link.href = img.src;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.appendChild(img);

    card.appendChild(link);
    grid.appendChild(card);
  }
}

// Wire up load more button
loadMoreBtn.addEventListener('click', () => {
  appendImages(12);
  // Scroll to show new images
  setTimeout(() => {
    loadMoreBtn.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, 100);
});

// Start the system
document.addEventListener('DOMContentLoaded', init);