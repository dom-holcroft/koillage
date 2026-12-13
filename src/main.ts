import { Pond } from "./pond";

const pond = new Pond();
pond.init().catch((error) => console.error("Failed to initialize pond:", error));
