#include "FoundCrypt.h"

#include "found_public.h"
#include "monocypher.h"

#ifdef FOUND_HAS_SECRET
#include "found_secret.h"
#endif

#include <stdint.h>
#include <string.h>

#include <random>
#include <vector>

static const char kFoundPrefix[] = "found1:";
static const size_t kFoundPrefixLen = 7;
static const size_t kEphLen = 32;
static const size_t kNonceLen = 24;
static const size_t kMacLen = 16;
static const size_t kBlobHeader = kEphLen + kNonceLen + kMacLen;

static bool fillRandom(uint8_t *buf, size_t len)
{
	try {
		std::random_device dev;
		size_t off = 0;
		while(off < len) {
			unsigned int r = dev();
			size_t n = len - off;
			if(n > sizeof(r)) {
				n = sizeof(r);
			}
			memcpy(buf + off, &r, n);
			off += n;
		}
		return true;
	} catch(...) {
		return false;
	}
}

static int hexValue(char c)
{
	if(c >= '0' && c <= '9') {
		return c - '0';
	}
	if(c >= 'a' && c <= 'f') {
		return c - 'a' + 10;
	}
	if(c >= 'A' && c <= 'F') {
		return c - 'A' + 10;
	}
	return -1;
}

static std::string toHex(const uint8_t *bytes, size_t len)
{
	static const char *digits = "0123456789abcdef";
	std::string out;
	out.resize(len * 2);
	for(size_t i = 0; i < len; i++) {
		out[i * 2] = digits[bytes[i] >> 4];
		out[i * 2 + 1] = digits[bytes[i] & 0x0f];
	}
	return out;
}

static bool fromHex(const std::string &text, std::vector<uint8_t> &out)
{
	if((text.size() % 2) != 0) {
		return false;
	}
	out.assign(text.size() / 2, 0);
	for(size_t i = 0; i < out.size(); i++) {
		int hi = hexValue(text[i * 2]);
		int lo = hexValue(text[i * 2 + 1]);
		if(hi < 0 || lo < 0) {
			return false;
		}
		out[i] = (uint8_t)((hi << 4) | lo);
	}
	return true;
}

static void wipeBytes(uint8_t *buf, size_t len)
{
	if(len != 0) {
		crypto_wipe(buf, len);
	}
}

static void wipeVector(std::vector<uint8_t> &buf)
{
	if(!buf.empty()) {
		crypto_wipe(&buf[0], buf.size());
	}
}

// AEAD key = BLAKE2b-256(shared || ephemeral public || recipient public || "found1").
static void deriveKey(uint8_t key[32], const uint8_t shared[32], const uint8_t ephemeral[32], const uint8_t recipient[32])
{
	crypto_blake2b_ctx ctx;
	crypto_blake2b_init(&ctx, 32);
	crypto_blake2b_update(&ctx, shared, 32);
	crypto_blake2b_update(&ctx, ephemeral, 32);
	crypto_blake2b_update(&ctx, recipient, 32);
	crypto_blake2b_update(&ctx, (const uint8_t *)"found1", 6);
	crypto_blake2b_final(&ctx, key);
	crypto_wipe(&ctx, sizeof(ctx));
}

static bool sharedIsZero(const uint8_t shared[32])
{
	uint8_t zeros[32];
	memset(zeros, 0, sizeof(zeros));
	int same = crypto_verify32(shared, zeros);
	crypto_wipe(zeros, sizeof(zeros));
	return same == 0;
}

std::string foundSeal(const std::string &plain)
{
	uint8_t secret[32];
	uint8_t ephemeral[32];
	uint8_t nonce[24];
	uint8_t shared[32];
	uint8_t key[32];
	uint8_t mac[16];
	uint8_t emptyByte = 0;
	std::vector<uint8_t> cipher(plain.size() == 0 ? 1 : plain.size());
	std::vector<uint8_t> blob;
	std::string stored;

	memset(secret, 0, sizeof(secret));
	memset(nonce, 0, sizeof(nonce));
	memset(shared, 0, sizeof(shared));
	memset(key, 0, sizeof(key));

	if(!fillRandom(secret, sizeof(secret)) || !fillRandom(nonce, sizeof(nonce))) {
		wipeBytes(secret, sizeof(secret));
		wipeBytes(nonce, sizeof(nonce));
		return "";
	}

	crypto_x25519_public_key(ephemeral, secret);
	crypto_x25519(shared, secret, kFoundPublicKey);
	wipeBytes(secret, sizeof(secret));
	if(sharedIsZero(shared)) {
		wipeBytes(shared, sizeof(shared));
		wipeBytes(nonce, sizeof(nonce));
		wipeBytes(ephemeral, sizeof(ephemeral));
		return "";
	}

	deriveKey(key, shared, ephemeral, kFoundPublicKey);
	wipeBytes(shared, sizeof(shared));

	const uint8_t *plainBytes = plain.empty() ? &emptyByte : (const uint8_t *)plain.data();
	crypto_aead_lock(&cipher[0], mac, key, nonce, kFoundPublicKey, 32, plainBytes, plain.size());
	wipeBytes(key, sizeof(key));

	blob.resize(kBlobHeader + plain.size());
	memcpy(&blob[0], ephemeral, kEphLen);
	memcpy(&blob[kEphLen], nonce, kNonceLen);
	memcpy(&blob[kEphLen + kNonceLen], mac, kMacLen);
	if(plain.size() != 0) {
		memcpy(&blob[kBlobHeader], &cipher[0], plain.size());
	}
	stored = std::string(kFoundPrefix) + toHex(&blob[0], blob.size());

	wipeBytes(nonce, sizeof(nonce));
	wipeBytes(mac, sizeof(mac));
	wipeBytes(ephemeral, sizeof(ephemeral));
	wipeVector(cipher);
	wipeVector(blob);
	return stored;
}

#ifdef FOUND_HAS_SECRET
bool foundOpen(const std::string &stored, std::string &plain)
{
	std::vector<uint8_t> blob;
	std::vector<uint8_t> opened;
	uint8_t shared[32];
	uint8_t key[32];
	uint8_t emptyByte = 0;
	size_t textSize = 0;
	int mismatch = 0;

	plain.clear();
	if(stored.size() < kFoundPrefixLen || stored.compare(0, kFoundPrefixLen, kFoundPrefix) != 0) {
		return false;
	}
	if(!fromHex(stored.substr(kFoundPrefixLen), blob)) {
		wipeVector(blob);
		return false;
	}
	if(blob.size() < kBlobHeader) {
		wipeVector(blob);
		return false;
	}

	textSize = blob.size() - kBlobHeader;
	crypto_x25519(shared, kFoundSecretKey, &blob[0]);
	if(sharedIsZero(shared)) {
		wipeBytes(shared, sizeof(shared));
		wipeVector(blob);
		return false;
	}

	deriveKey(key, shared, &blob[0], kFoundPublicKey);
	wipeBytes(shared, sizeof(shared));

	opened.assign(textSize == 0 ? 1 : textSize, 0);
	mismatch = crypto_aead_unlock(&opened[0], &blob[kEphLen + kNonceLen], key, &blob[kEphLen],
		kFoundPublicKey, 32, textSize == 0 ? &emptyByte : &blob[kBlobHeader], textSize);
	wipeBytes(key, sizeof(key));
	wipeVector(blob);
	if(mismatch != 0) {
		wipeVector(opened);
		plain.clear();
		return false;
	}

	if(textSize != 0) {
		plain.assign((const char *)&opened[0], textSize);
	}
	wipeVector(opened);
	return true;
}
#endif
